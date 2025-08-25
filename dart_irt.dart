/// dart_irt - IRT (Item Response Theory) library for Dart/Flutter
/// 
/// Pure Dart implementation of Rasch (1PL), 2PL/3PL (dichotomous), RSM, PCM with EM/MML.
/// Includes CAT helpers, DIF (Mantel–Haenszel), person estimators (EAP/MLE/WLE),
/// fit indices (Infit/Outfit, person-fit U) and simple simulation utilities.
/// No external dependencies. Requires Dart >= 3 for record types.
library dart_irt;

import 'dart:math' as math;

// =============================================================
// Math utilities
// =============================================================
class IrtMath {
  static const double tiny = 1e-12;

  static double sigmoid(double x) {
    if (x < -35.0) return 0.0;
    if (x > 35.0) return 1.0;
    return 1.0 / (1.0 + math.exp(-x));
  }

  static double logit(double p) {
    final pp = clampDouble(p, tiny, 1.0 - tiny);
    return math.log(pp / (1.0 - pp));
  }

  static double phi(double x) => math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi);

  static double logSumExp(List<double> logVals, [List<double>? w]) {
    double m = -double.infinity;
    for (final v in logVals) {
      if (v > m) m = v;
    }
    double sum = 0.0;
    if (w == null) {
      for (final v in logVals) sum += math.exp(v - m);
    } else {
      for (int i = 0; i < logVals.length; i++) sum += w[i] * math.exp(logVals[i] - m);
    }
    return m + math.log(sum);
  }

  // Complementary error function approximation (enough for p-values)
  static double erfc(double x) {
    const p = 0.3275911;
    final t = 1.0 / (1.0 + p * x.abs());
    const a1 = 0.254829592;
    const a2 = -0.284496736;
    const a3 = 1.421413741;
    const a4 = -1.453152027;
    const a5 = 1.061405429;
    final poly = (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t;
    final erf = 1.0 - poly * math.exp(-x * x);
    final cc = 1.0 - erf;
    return x >= 0 ? cc : 2.0 - cc;
  }

  static double clamp01(double x, [double eps = tiny]) =>
      x < eps ? eps : (x > 1 - eps ? 1 - eps : x);

  static double clampDouble(double x, double lo, double hi) =>
      x < lo ? lo : (x > hi ? hi : x);
}

// Shorthand
double clamp01(double x, [double eps = IrtMath.tiny]) =>
    IrtMath.clamp01(x, eps);
double clampDouble(double x, double lo, double hi) =>
    IrtMath.clampDouble(x, lo, hi);

// =============================================================
// Quadrature grids
// =============================================================
class Quad {
  final List<double> nodes;   // theta points
  final List<double> weights; // normalized under N(0,1)
  const Quad(this.nodes, this.weights);

  factory Quad.denseGrid({int nPoints = 121, double lo = -5.0, double hi = 5.0}) {
    assert(nPoints >= 41 && nPoints % 2 == 1, 'nPoints should be odd and >= 41');
    final dx = (hi - lo) / (nPoints - 1);
    final nodes = List<double>.generate(nPoints, (i) => lo + i * dx);
    final w = List<double>.generate(nPoints, (i) => IrtMath.phi(nodes[i]) * dx);
    final sum = w.fold<double>(0.0, (a, b) => a + b);
    for (int i = 0; i < w.length; i++) w[i] /= sum;
    return Quad(nodes, w);
  }

  factory Quad.gaussHermite41() {
    // Tabulated (29 points used here as a compact symmetric set)
    const List<double> z = [
      -6.267204833410906, -5.425336627413553, -4.747189709114734, -4.159533438017006,
      -3.637829015558677, -3.164775281373263, -2.730789519100603, -2.32813560212363,
      -1.951787990916254, -1.596771313361, -1.258990119605, -0.934862510241,
      -0.621102946734, -0.314372873493, 0.0, 0.314372873493, 0.621102946734,
      0.934862510241, 1.258990119605, 1.596771313361, 1.951787990916254,
      2.32813560212363, 2.730789519100603, 3.164775281373263, 3.637829015558677,
      4.159533438017006, 4.747189709114734, 5.425336627413553, 6.267204833410906
    ];
    const List<double> wGH = [
      1.529571770532235e-17, 1.080276720662476e-13, 1.065658977285226e-10, 3.17031547899558e-08,
      3.95204333573059e-06, 2.288646386609e-04, 6.721627301809e-03, 0.108388523777, 9.953982235e-02,
      5.5668567116e-01, 1.761400713, 3.425702815, 4.500745170, 4.007099277, 2.654807474,
      4.007099277, 4.500745170, 3.425702815, 1.761400713, 5.5668567116e-01, 9.953982235e-02,
      0.108388523777, 6.721627301809e-03, 2.288646386609e-04, 3.95204333573059e-06,
      3.17031547899558e-08, 1.065658977285226e-10, 1.080276720662476e-13, 1.529571770532235e-17
    ];
    final nodes = List<double>.generate(z.length, (i) => math.sqrt(2.0) * z[i]);
    final w = List<double>.generate(wGH.length, (i) => wGH[i] / math.sqrt(math.pi));
    final sum = w.fold<double>(0.0, (a, b) => a + b);
    for (int i = 0; i < w.length; i++) w[i] /= sum;
    return Quad(nodes, w);
  }
}

// =============================================================
// Result containers
// =============================================================
class RaschResult {
  final List<double> b; // item difficulties (mean=0)
  final List<double> seB;
  final List<double> thetaEap;
  final List<double> seTheta;
  final List<double> infit;
  final List<double> outfit;
  final List<double> personFitU;
  final int iterations;
  final double loglik;
  final List<double> quadNodes;
  final List<double> quadWeights;
  RaschResult({
    required this.b,
    required this.seB,
    required this.thetaEap,
    required this.seTheta,
    required this.infit,
    required this.outfit,
    required this.personFitU,
    required this.iterations,
    required this.loglik,
    required this.quadNodes,
    required this.quadWeights,
  });
}

class DichoResult {
  final List<double> a; // discrimination
  final List<double> b; // difficulty (mean-centered)
  final List<double> c; // guessing (3PL)
  final List<double> seB; // approx SE for b
  final int iterations;
  final double loglik;
  DichoResult({
    required this.a,
    required this.b,
    required this.c,
    required this.seB,
    required this.iterations,
    required this.loglik,
  });
}

class RsmResult {
  final List<double> b; // item locations (mean=0)
  final List<double> tau; // common step thresholds (tau[0]=0, mean-centered)
  final int iterations;
  final double loglik;
  RsmResult({required this.b, required this.tau, required this.iterations, required this.loglik});
}

class PcmResult {
  final List<double> b; // item locations (mean=0)
  final List<List<double>> delta; // item-specific step parameters (delta[j][0]=0)
  final int iterations;
  final double loglik;
  PcmResult({required this.b, required this.delta, required this.iterations, required this.loglik});
}

class DifMhResult {
  final double alphaMH; // common odds ratio
  final double deltaMH; // ETS scale ≈ -2.35 * ln(alpha)
  final double chi2; // MH chi-square (df=1)
  final double p; // p-value
  DifMhResult({required this.alphaMH, required this.deltaMH, required this.chi2, required this.p});
}

// =============================================================
// Rasch 1PL (EM/MML)
// =============================================================
class RaschEM {
  final Quad quad;
  final double ridge;
  final double tol;
  final int maxIter;
  final double stepDamping;
  final bool verbose;
  RaschEM({
    Quad? quad,
    this.ridge = 1e-3,
    this.tol = 1e-5,
    this.maxIter = 200,
    this.stepDamping = 0.5,
    this.verbose = false,
  }) : quad = quad ?? Quad.denseGrid();

  // Prepare dichotomous matrix: 0/1/null
  (List<List<double>> X, List<List<bool>> mask) _prep(List<List<num?>> raw) {
    final N = raw.length;
    if (N == 0) {
      throw ArgumentError('Empty X');
    }
    final J = raw[0].length;
    if (J == 0) {
      throw ArgumentError('X must have at least 1 column');
    }
    final X = List.generate(N, (_) => List<double>.filled(J, 0.0));
    final M = List.generate(N, (_) => List<bool>.filled(J, false));
    for (int i = 0; i < N; i++) {
      if (raw[i].length != J) {
        throw ArgumentError('All rows must have equal length');
      }
      for (int j = 0; j < J; j++) {
        final v = raw[i][j];
        if (v == null || (v is double && v.isNaN)) {
          M[i][j] = false;
          X[i][j] = 0.0;
        } else {
          final d = v.toDouble();
          if (d != 0.0 && d != 1.0) {
            throw ArgumentError('Only 0/1/null allowed at ($i,$j)=$d');
          }
          M[i][j] = true;
          X[i][j] = d;
        }
      }
    }
    // item separation check
    for (int j = 0; j < J; j++) {
      int obs = 0;
      double sum = 0.0;
      for (int i = 0; i < N; i++) {
        if (M[i][j]) {
          obs++;
          sum += X[i][j];
        }
      }
      if (obs > 0 && (sum == 0.0 || sum == obs.toDouble())) {
        throw ArgumentError('Item $j is all 0 or all 1 (separation)');
      }
    }
    // person separation check
    for (int i = 0; i < N; i++) {
      int obs = 0;
      double sum = 0.0;
      for (int j = 0; j < J; j++) {
        if (M[i][j]) {
          obs++;
          sum += X[i][j];
        }
      }
      if (obs > 0 && (sum == 0.0 || sum == obs.toDouble())) {
        throw ArgumentError('Person $i has all 0 or all 1 (separation)');
      }
    }
    return (X, M);
  }

  RaschResult fit(
    List<List<num?>> raw, {
    List<bool>? anchorMask,
    List<double>? anchorB,
  }) {
    final (X, mask) = _prep(raw);
    final J = X[0].length, N = X.length;
    final th = quad.nodes, w = quad.weights;

    // init b: -logit(p)
    final b = List<double>.filled(J, 0.0);
    for (int j = 0; j < J; j++) {
      int obs = 0;
      double sum = 0.0;
      for (int i = 0; i < N; i++) {
        if (mask[i][j]) {
          obs++;
          sum += X[i][j];
        }
      }
      final p = (obs == 0 ? 0.5 : (sum / obs));
      b[j] = -IrtMath.logit(p);
    }

    if ((anchorMask == null) != (anchorB == null)) {
      throw ArgumentError('Provide both anchorMask and anchorB together, or none.');
    }
    if (anchorMask == null) {
      final m = b.reduce((a, c) => a + c) / J;
      for (int j = 0; j < J; j++) b[j] -= m;
    } else {
      if (anchorMask.length != J || anchorB!.length != J) {
        throw ArgumentError('anchorMask/anchorB length must match item count');
      }
      for (int j = 0; j < J; j++) {
        if (anchorMask[j]) b[j] = anchorB[j];
      }
      final free = <int>[];
      for (int j = 0; j < J; j++) {
        if (!anchorMask[j]) free.add(j);
      }
      if (free.isNotEmpty) {
        final m = free.map((j) => b[j]).reduce((a, c) => a + c) / free.length;
        for (final j in free) b[j] -= m;
      }
    }

    double prevLL = -double.infinity;
    int it = 0;

    List<List<double>> _cacheLogP(double theta) {
      final logP = List<double>.filled(J, 0.0);
      final logQ = List<double>.filled(J, 0.0);
      for (int j = 0; j < J; j++) {
        final pp = clamp01(IrtMath.sigmoid(theta - b[j]));
        logP[j] = math.log(pp);
        logQ[j] = math.log(1 - pp);
      }
      return [logP, logQ];
    }

    for (it = 1; it <= maxIter; it++) {
      // E-step
      final gamma = List.generate(N, (_) => List<double>.filled(th.length, 0.0));
      double currLL = 0.0;

      final cacheP = <List<double>>[];
      final cacheQ = <List<double>>[];
      for (int m = 0; m < th.length; m++) {
        final pq = _cacheLogP(th[m]);
        cacheP.add(pq[0]);
        cacheQ.add(pq[1]);
      }

      for (int i = 0; i < N; i++) {
        final logs = List<double>.filled(th.length, 0.0);
        for (int m = 0; m < th.length; m++) {
          double s = 0.0;
          final lp = cacheP[m], lq = cacheQ[m];
          for (int j = 0; j < J; j++) {
            if (!mask[i][j]) continue;
            s += (X[i][j] > 0.0 ? lp[j] : lq[j]);
          }
          logs[m] = s;
        }
        final lse = IrtMath.logSumExp(logs, w);
        currLL += lse;
        for (int m = 0; m < th.length; m++) {
          gamma[i][m] = w[m] * math.exp(logs[m] - lse);
        }
      }

      // M-step: update b via Newton
      final bNew = List<double>.from(b);
      for (int j = 0; j < J; j++) {
        if (anchorMask != null && anchorMask[j]) {
          bNew[j] = b[j];
          continue;
        }
        final obs = <int>[];
        for (int i = 0; i < N; i++) {
          if (mask[i][j]) obs.add(i);
        }
        if (obs.isEmpty) continue;

        double bj = b[j];
        for (int rep = 0; rep < 25; rep++) {
          double A = 0.0, B = 0.0, d = ridge;
          for (final i in obs) {
            for (int m = 0; m < th.length; m++) {
              final p = IrtMath.sigmoid(th[m] - bj);
              final g = gamma[i][m];
              A += g * X[i][j];
              B += g * p;
              d += g * p * (1 - p);
            }
          }
          final step = (A - B) / d;
          if (step.abs() < 1e-8) break;
          bj += stepDamping * step;
        }
        bNew[j] = bj;
      }
      // identification
      if (anchorMask == null) {
        final m = bNew.reduce((a, c) => a + c) / J;
        for (int j = 0; j < J; j++) bNew[j] -= m;
      } else {
        final free = <int>[];
        for (int j = 0; j < J; j++) {
          if (!anchorMask[j]) free.add(j);
        }
        if (free.isNotEmpty) {
          final m = free.map((j) => bNew[j]).reduce((a, c) => a + c) / free.length;
          for (final j in free) bNew[j] -= m;
        }
      }

      double maxDelta = 0.0;
      for (int j = 0; j < J; j++) {
        final d = (bNew[j] - b[j]).abs();
        if (d > maxDelta) maxDelta = d;
        b[j] = bNew[j];
      }
      if (verbose) {
        // ignore: avoid_print
        print('Iter ${it.toString().padLeft(3, '0')} | ll=${currLL.toStringAsFixed(4)} | max|Δb|=${maxDelta.toStringAsExponential(2)}');
      }
      if ((currLL - prevLL).abs() < tol && maxDelta < tol) {
        prevLL = currLL;
        break;
      }
      prevLL = currLL;
    }

    // Final posterior + EAP
    final gamma = List.generate(N, (_) => List<double>.filled(th.length, 0.0));
    final thetaEap = List<double>.filled(N, 0.0);
    final seTheta = List<double>.filled(N, 0.0);
    double finalLL = 0.0;
    for (int i = 0; i < N; i++) {
      final logs = List<double>.filled(th.length, 0.0);
      for (int m = 0; m < th.length; m++) {
        double s = 0.0;
        for (int j = 0; j < J; j++) {
          if (!mask[i][j]) continue;
          final p = clamp01(IrtMath.sigmoid(th[m] - b[j]));
          s += (X[i][j] > 0.0 ? math.log(p) : math.log(1 - p));
        }
        logs[m] = s;
      }
      final lse = IrtMath.logSumExp(logs, w);
      finalLL += lse;
      double post = 0.0;
      for (int m = 0; m < th.length; m++) {
        final g = w[m] * math.exp(logs[m] - lse);
        gamma[i][m] = g;
        post += g;
      }
      for (int m = 0; m < th.length; m++) {
        gamma[i][m] /= post;
      }
      double mu = 0.0, mu2 = 0.0;
      for (int m = 0; m < th.length; m++) {
        final g = gamma[i][m];
        final t = th[m];
        mu += g * t;
        mu2 += g * t * t;
      }
      thetaEap[i] = mu;
      seTheta[i] = math.sqrt(math.max(IrtMath.tiny, mu2 - mu * mu));
    }

    // SE(b)
    final seB = List<double>.filled(J, double.nan);
    for (int j = 0; j < J; j++) {
      double info = ridge;
      for (int i = 0; i < N; i++) {
        if (!mask[i][j]) continue;
        for (int m = 0; m < th.length; m++) {
          final p = IrtMath.sigmoid(th[m] - b[j]);
          info += gamma[i][m] * p * (1 - p);
        }
      }
      seB[j] = 1.0 / math.sqrt(info);
    }

    // Fit indices
    final infit = List<double>.filled(J, double.nan),
        outfit = List<double>.filled(J, double.nan),
        personU = List<double>.filled(N, double.nan);

    for (int j = 0; j < J; j++) {
      double sumW = 0.0, sumWR = 0.0, sumR = 0.0;
      int n = 0;
      for (int i = 0; i < N; i++) {
        if (!mask[i][j]) continue;
        final p = IrtMath.sigmoid(thetaEap[i] - b[j]);
        final v = p * (1 - p);
        final r = X[i][j] - p;
        sumW += v;
        sumWR += v * (r * r) / math.max(IrtMath.tiny, v);
        sumR += (r * r) / math.max(IrtMath.tiny, v);
        n++;
      }
      if (n > 0) {
        infit[j] = sumWR / math.max(IrtMath.tiny, sumW);
        outfit[j] = sumR / n;
      }
    }
    for (int i = 0; i < N; i++) {
      double s = 0.0;
      int n = 0;
      for (int j = 0; j < J; j++) {
        if (!mask[i][j]) continue;
        final p = IrtMath.sigmoid(thetaEap[i] - b[j]);
        s += (X[i][j] - p);
        n++;
      }
      personU[i] = n == 0 ? double.nan : s / math.sqrt(n.toDouble());
    }

    return RaschResult(
      b: b,
      seB: seB,
      thetaEap: thetaEap,
      seTheta: seTheta,
      infit: infit,
      outfit: outfit,
      personFitU: personU,
      iterations: it,
      loglik: finalLL,
      quadNodes: th,
      quadWeights: w,
    );
  }

  // Convenience
  List<List<double>> icc(List<double> theta, List<double> b) {
    final M = theta.length, J = b.length;
    final out = List.generate(M, (_) => List<double>.filled(J, 0.0));
    for (int m = 0; m < M; m++) {
      for (int j = 0; j < J; j++) {
        out[m][j] = IrtMath.sigmoid(theta[m] - b[j]);
      }
    }
    return out;
  }

  List<List<double>> itemInformation(List<double> theta, List<double> b) {
    final M = theta.length, J = b.length;
    final out = List.generate(M, (_) => List<double>.filled(J, 0.0));
    for (int m = 0; m < M; m++) {
      for (int j = 0; j < J; j++) {
        final p = IrtMath.sigmoid(theta[m] - b[j]);
        out[m][j] = p * (1 - p);
      }
    }
    return out;
  }

  List<double> testInformation(List<double> theta, List<double> b) {
    final info = itemInformation(theta, b);
    final M = theta.length, J = b.length;
    final sum = List<double>.filled(M, 0.0);
    for (int m = 0; m < M; m++) {
      double s = 0.0;
      for (int j = 0; j < J; j++) s += info[m][j];
      sum[m] = s;
    }
    return sum;
  }

  // Person estimators (standalone)
  double personMLE(List<num?> row, List<double> b, {double tol = 1e-6, int maxIter = 50}) {
    int obs = 0;
    double sum = 0.0;
    for (int j = 0; j < b.length; j++) {
      final v = row[j];
      if (v == null || (v is double && v.isNaN)) continue;
      obs++;
      sum += v.toDouble();
    }
    double p0 = (obs == 0 ? 0.5 : (sum / obs));
    double th = IrtMath.logit(p0);
    for (int it = 0; it < maxIter; it++) {
      double g = 0.0, H = 0.0;
      for (int j = 0; j < b.length; j++) {
        final v = row[j];
        if (v == null || (v is double && v.isNaN)) continue;
        final p = IrtMath.sigmoid(th - b[j]);
        g += (v.toDouble() - p);
        H -= p * (1 - p);
      }
      if (H == 0) break;
      final step = g / H;
      if (step.abs() < tol) break;
      th += step;
    }
    return th;
  }

  double personWLE(List<num?> row, List<double> b, {double tol = 1e-6, int maxIter = 50}) {
    final thMLE = personMLE(row, b, tol: tol, maxIter: maxIter);
    double A = 0.0, B = 0.0;
    for (int j = 0; j < b.length; j++) {
      final v = row[j];
      if (v == null || (v is double && v.isNaN)) continue;
      final p = IrtMath.sigmoid(thMLE - b[j]);
      final q = 1 - p;
      B += p * q;
      A += (0.5 - p);
    }
    if (B.abs() < 1e-12) return thMLE;
    return thMLE + (A / B);
  }

  // CAT helpers
  int nextBestItemFisher(double theta, List<double> b, {Set<int>? asked}) {
    int best = 0;
    double bestV = -1.0;
    for (int j = 0; j < b.length; j++) {
      if (asked != null && asked.contains(j)) continue;
      final p = IrtMath.sigmoid(theta - b[j]);
      final v = p * (1 - p);
      if (v > bestV) {
        bestV = v;
        best = j;
      }
    }
    return best;
  }

  int nextBestItemKL(double theta, List<double> b, {Set<int>? asked, double delta = 0.3}) {
    int best = 0;
    double bestV = -1.0;
    double kl(double p, double q) {
      final pp = clamp01(p), qq = clamp01(q);
      return pp * math.log(pp / qq) + (1 - pp) * math.log((1 - pp) / (1 - qq));
    }

    for (int j = 0; j < b.length; j++) {
      if (asked != null && asked.contains(j)) continue;
      final p = IrtMath.sigmoid(theta - b[j]);
      final p1 = IrtMath.sigmoid(theta + delta - b[j]);
      final p2 = IrtMath.sigmoid(theta - delta - b[j]);
      final score = kl(p, p1) + kl(p, p2);
      if (score > bestV) {
        bestV = score;
        best = j;
      }
    }
    return best;
  }
}

// =============================================================
// 2PL / 3PL (EM/MML) – dichotomous
// =============================================================
enum DichoModel { rasch1PL, twoPL, threePL }

class IrtDichoEM {
  final Quad quad;
  final DichoModel model;
  final double ridge;
  final double tol;
  final int maxIter;
  final double stepDamping;
  final bool verbose;
  final double minA, maxA; // discrimination bounds
  final double minC, maxC; // guessing bounds
  final double cPriorK;    // weak beta prior strength for c regularization (0 = off)

  IrtDichoEM({
    Quad? quad,
    this.model = DichoModel.twoPL,
    this.ridge = 1e-3,
    this.tol = 1e-5,
    this.maxIter = 200,
    this.stepDamping = 0.5,
    this.verbose = false,
    this.minA = 0.25,
    this.maxA = 3.0,
    this.minC = 0.0,
    this.maxC = 0.35,
    this.cPriorK = 0.0, // set small (e.g., 1e-3) if needed
  }) : quad = quad ?? Quad.denseGrid();

  static double _P(double theta, double a, double b, double c) {
    final z = a * (theta - b);
    double sig;
    if (z < -35) {
      sig = 0;
    } else if (z > 35) {
      sig = 1;
    } else {
      sig = 1 / (1 + math.exp(-z));
    }
    return c + (1 - c) * sig;
  }

  (List<List<double>> X, List<List<bool>> mask) _prep(List<List<num?>> raw) {
    final N = raw.length;
    if (N == 0) throw ArgumentError('Empty X');
    final J = raw[0].length;
    if (J == 0) throw ArgumentError('X must have at least 1 column');
    final X = List.generate(N, (_) => List<double>.filled(J, 0.0));
    final M = List.generate(N, (_) => List<bool>.filled(J, false));
    for (int i = 0; i < N; i++) {
      if (raw[i].length != J) throw ArgumentError('All rows must have equal length');
      for (int j = 0; j < J; j++) {
        final v = raw[i][j];
        if (v == null || (v is double && v.isNaN)) {
          M[i][j] = false;
        } else {
          final d = v.toDouble();
          if (d != 0.0 && d != 1.0) throw ArgumentError('Only 0/1/null');
          M[i][j] = true;
          X[i][j] = d;
        }
      }
    }
    // item separation check
    for (int j = 0; j < J; j++) {
      int obs = 0;
      double sum = 0;
      for (int i = 0; i < N; i++) {
        if (M[i][j]) {
          obs++;
          sum += X[i][j];
        }
      }
      if (obs > 0 && (sum == 0 || sum == obs.toDouble())) {
        throw ArgumentError('Separation at item $j');
      }
    }
    // person separation check
    for (int i = 0; i < N; i++) {
      int obs = 0;
      double sum = 0.0;
      for (int j = 0; j < J; j++) {
        if (M[i][j]) {
          obs++;
          sum += X[i][j];
        }
      }
      if (obs > 0 && (sum == 0.0 || sum == obs.toDouble())) {
        throw ArgumentError('Person $i has all 0 or all 1 (separation)');
      }
    }
    return (X, M);
  }

  DichoResult fit(List<List<num?>> raw) {
    final (X, mask) = _prep(raw);
    final N = X.length, J = X[0].length;
    final th = quad.nodes, w = quad.weights;

    final a = List<double>.filled(J, 1.0),
        b = List<double>.filled(J, 0.0),
        c = List<double>.filled(J, 0.0);

    // init b by -logit(p)
    for (int j = 0; j < J; j++) {
      int obs = 0;
      double sum = 0;
      for (int i = 0; i < N; i++) {
        if (mask[i][j]) {
          obs++;
          sum += X[i][j];
        }
      }
      final p = (obs == 0 ? 0.5 : (sum / obs));
      b[j] = -IrtMath.logit(p);
    }
    final mb = b.reduce((x, y) => x + y) / J;
    for (int j = 0; j < J; j++) b[j] -= mb;

    double prevLL = -double.infinity;
    int it = 0;

    for (it = 1; it <= maxIter; it++) {
      // E-step
      final gamma = List.generate(N, (_) => List<double>.filled(th.length, 0.0));
      double currLL = 0.0;

      for (int i = 0; i < N; i++) {
        final logs = List<double>.filled(th.length, 0.0);
        for (int m = 0; m < th.length; m++) {
          double s = 0.0;
          for (int j = 0; j < J; j++) {
            if (!mask[i][j]) continue;
            final P = clamp01(_P(th[m], a[j], b[j], c[j]));
            s += (X[i][j] > 0 ? math.log(P) : math.log(1 - P));
          }
          logs[m] = s;
        }
        final lse = IrtMath.logSumExp(logs, w);
        currLL += lse;
        for (int m = 0; m < th.length; m++) {
          gamma[i][m] = w[m] * math.exp(logs[m] - lse);
        }
      }

      // M-step: coordinate Newton per item
      for (int j = 0; j < J; j++) {
        // update b
        for (int rep = 0; rep < 20; rep++) {
          double g = 0.0, H = ridge;
          for (int i = 0; i < N; i++) {
            if (!mask[i][j]) continue;
            for (int m = 0; m < th.length; m++) {
              final P = _P(th[m], a[j], b[j], c[j]);
              final q = 1 - P;
              final s = clamp01((P - c[j]) / (1 - c[j]));
              final dPdb = -a[j] * s * (1 - s) * (1 - c[j]);
              g += gamma[i][m] * (X[i][j] - P) * (dPdb / (P * q));
              H += gamma[i][m] * (dPdb * dPdb) / (P * q);
            }
          }
          final step = g / H;
          if (step.abs() < 1e-7) break;
          b[j] += stepDamping * step;
        }

        // update a (2PL/3PL)
        if (model != DichoModel.rasch1PL) {
          for (int rep = 0; rep < 15; rep++) {
            double g = 0.0, H = ridge;
            for (int i = 0; i < N; i++) {
              if (!mask[i][j]) continue;
              for (int m = 0; m < th.length; m++) {
                final P = _P(th[m], a[j], b[j], c[j]);
                final q = 1 - P;
                final s = clamp01((P - c[j]) / (1 - c[j]));
                final dPda = (th[m] - b[j]) * s * (1 - s) * (1 - c[j]);
                g += gamma[i][m] * (X[i][j] - P) * (dPda / (P * q));
                H += gamma[i][m] * (dPda * dPda) / (P * q);
              }
            }
            final step = g / H;
            if (step.abs() < 1e-7) break;
            a[j] = clampDouble(a[j] + stepDamping * step, minA, maxA);
          }
        }

        // update c (3PL) + weak prior (optional)
        if (model == DichoModel.threePL) {
          for (int rep = 0; rep < 12; rep++) {
            double g = 0.0, H = ridge;
            for (int i = 0; i < N; i++) {
              if (!mask[i][j]) continue;
              for (int m = 0; m < th.length; m++) {
                final P = _P(th[m], a[j], b[j], c[j]);
                final q = 1 - P;
                final z = a[j] * (th[m] - b[j]);
                final sig = (z < -35)
                    ? 0.0
                    : (z > 35)
                        ? 1.0
                        : 1.0 / (1.0 + math.exp(-z));
                final dPdc = 1.0 - sig; // ≈ derivative wrt c
                g += gamma[i][m] * (X[i][j] - P) * (dPdc / (P * q));
                H += gamma[i][m] * (dPdc * dPdc) / (P * q);
              }
            }
            // weak Beta prior on c ~ Beta(α,β) with α=1+Kc, β=1+Kc (center ~0.5 but bounds shrink)
            if (cPriorK > 0) {
              final cc = clamp01(c[j], 1e-9);
              g += cPriorK * ((1 - 2 * cc) / (cc * (1 - cc)));
              H += cPriorK * ((1 / (cc * cc)) + (1 / ((1 - cc) * (1 - cc))));
            }
            final step = g / H;
            if (step.abs() < 1e-7) break;
            c[j] = clampDouble(c[j] + stepDamping * step, minC, maxC);
          }
        }
      }

      // identification for b
      final meanB = b.reduce((x, y) => x + y) / J;
      for (int j = 0; j < J; j++) b[j] -= meanB;

      if ((currLL - prevLL).abs() < tol) {
        prevLL = currLL;
        break;
      }
      prevLL = currLL;
    }

    // crude SE(b)
    final seB = List<double>.filled(J, double.nan);
    for (int j = 0; j < J; j++) {
      double info = ridge;
      for (int i = 0; i < N; i++) {
        if (!mask[i][j]) continue;
        for (final t in th) {
          final P = _P(t, a[j], b[j], c[j]);
          info += P * (1 - P);
        }
      }
      seB[j] = 1.0 / math.sqrt(info + 1e-12);
    }
    // Not: a ve c için SE’ler eklenebilir (tam FIM gerekli).

    return DichoResult(a: a, b: b, c: c, seB: seB, iterations: it, loglik: prevLL);
  }
}

// =============================================================
// Polytomous: Rating Scale Model (Andrich)
// =============================================================
class RsmEM {
  final Quad quad;
  final int maxCat; // 0..K
  final double ridge, tol;
  final int maxIter;
  final double stepDamping;
  final bool verbose;
  RsmEM({
    Quad? quad,
    required this.maxCat,
    this.ridge = 1e-3,
    this.tol = 1e-5,
    this.maxIter = 200,
    this.stepDamping = 0.5,
    this.verbose = false,
  }) : quad = quad ?? Quad.denseGrid();

  List<double> _pk(double theta, double bj, List<double> tau) {
    final K = maxCat;
    final a = List<double>.filled(K + 1, 0.0);
    for (int k = 0; k <= K; k++) {
      double s = 0.0;
      for (int sIdx = 1; sIdx <= k; sIdx++) {
        s += (theta - bj - tau[sIdx]);
      }
      a[k] = s;
    }
    double m = a.reduce((x, y) => x > y ? x : y);
    double Z = 0.0;
    for (int k = 0; k <= K; k++) Z += math.exp(a[k] - m);
    final p = List<double>.filled(K + 1, 0.0);
    for (int k = 0; k <= K; k++) p[k] = math.exp(a[k] - m) / Z;
    return p;
  }

  RsmResult fit(List<List<num?>> raw) {
    final N = raw.length, J = raw[0].length, K = maxCat;
    final th = quad.nodes, w = quad.weights;
    final X = List.generate(N, (_) => List<int>.filled(J, 0));
    final M = List.generate(N, (_) => List<bool>.filled(J, false));
    for (int i = 0; i < N; i++) {
      if (raw[i].length != J) throw ArgumentError('All rows must have equal length');
      for (int j = 0; j < J; j++) {
        final v = raw[i][j];
        if (v == null || (v is double && v.isNaN)) {
          M[i][j] = false;
        } else {
          final d = v.toInt();
          if (d < 0 || d > K) throw ArgumentError('Values must be 0..$K or null');
          M[i][j] = true;
          X[i][j] = d;
        }
      }
    }

    final b = List<double>.filled(J, 0.0);
    final tau = List<double>.filled(K + 1, 0.0);
    tau[0] = 0.0;

    double prevLL = -double.infinity;
    int it = 0;
    for (it = 1; it <= maxIter; it++) {
      // E-step
      final gamma = List.generate(N, (_) => List<double>.filled(th.length, 0.0));
      double currLL = 0.0;
      for (int i = 0; i < N; i++) {
        final logs = List<double>.filled(th.length, 0.0);
        for (int m = 0; m < th.length; m++) {
          double s = 0.0;
          for (int j = 0; j < J; j++) {
            if (!M[i][j]) continue;
            final p = _pk(th[m], b[j], tau);
            final idx = X[i][j];
            s += math.log(clamp01(p[idx]));
          }
          logs[m] = s;
        }
        final lse = IrtMath.logSumExp(logs, w);
        currLL += lse;
        for (int m = 0; m < th.length; m++) {
          gamma[i][m] = w[m] * math.exp(logs[m] - lse);
        }
      }

      // M-step: update b and tau using score/variance approximations
      for (int j = 0; j < J; j++) {
        for (int rep = 0; rep < 20; rep++) {
          double g = 0.0, H = ridge;
          for (int i = 0; i < N; i++) {
            if (!M[i][j]) continue;
            for (int m = 0; m < th.length; m++) {
              final p = _pk(th[m], b[j], tau);
              final ind = X[i][j];
              double Ex = 0.0, Ex2 = 0.0;
              for (int k = 0; k <= K; k++) {
                Ex += k * p[k];
                Ex2 += k * k * p[k];
              }
              g += gamma[i][m] * (ind - Ex);
              H += gamma[i][m] * (Ex2 - Ex * Ex) + ridge;
            }
          }
          final step = g / H;
          if (step.abs() < 1e-7) break;
          b[j] += stepDamping * step;
        }
      }
      for (int sIdx = 1; sIdx <= K; sIdx++) {
        for (int rep = 0; rep < 20; rep++) {
          double g = 0.0, H = ridge;
          for (int i = 0; i < N; i++) {
            for (int j = 0; j < J; j++) {
              if (!M[i][j]) continue;
              for (int m = 0; m < th.length; m++) {
                final p = _pk(th[m], b[j], tau);
                final ind = (X[i][j] >= sIdx) ? 1.0 : 0.0;
                final Es = p.sublist(sIdx).fold<double>(0.0, (a, c) => a + c);
                g += gamma[i][m] * (ind - Es);
                H += gamma[i][m] * (Es * (1 - Es)) + ridge;
              }
            }
          }
          final step = g / H;
          if (step.abs() < 1e-7) break;
          tau[sIdx] += stepDamping * step;
        }
      }
      // constraints
      final meanTau = tau.sublist(1).reduce((x, y) => x + y) / K;
      for (int sIdx = 1; sIdx <= K; sIdx++) tau[sIdx] -= meanTau;
      final meanB = b.reduce((x, y) => x + y) / J;
      for (int j = 0; j < J; j++) b[j] -= meanB;

      if ((currLL - prevLL).abs() < tol) {
        prevLL = currLL;
        break;
      }
      prevLL = currLL;
    }
    return RsmResult(b: b, tau: tau, iterations: it, loglik: prevLL);
  }
}

// =============================================================
// Polytomous: Partial Credit Model (Masters)
// =============================================================
class PcmEM {
  final Quad quad;
  final int maxCat;
  final double ridge, tol;
  final int maxIter;
  final double stepDamping;
  final bool verbose;
  PcmEM({
    Quad? quad,
    required this.maxCat,
    this.ridge = 1e-3,
    this.tol = 1e-5,
    this.maxIter = 200,
    this.stepDamping = 0.5,
    this.verbose = false,
  }) : quad = quad ?? Quad.denseGrid();

  List<double> _pk(double theta, double bj, List<double> delta) {
    final K = maxCat;
    final a = List<double>.filled(K + 1, 0.0);
    for (int k = 0; k <= K; k++) {
      double s = 0.0;
      for (int sIdx = 1; sIdx <= k; sIdx++) {
        s += (theta - bj - delta[sIdx]);
      }
      a[k] = s;
    }
    double m = a.reduce((x, y) => x > y ? x : y);
    double Z = 0.0;
    for (int k = 0; k <= K; k++) Z += math.exp(a[k] - m);
    final p = List<double>.filled(K + 1, 0.0);
    for (int k = 0; k <= K; k++) p[k] = math.exp(a[k] - m) / Z;
    return p;
  }

  PcmResult fit(List<List<num?>> raw) {
    final N = raw.length, J = raw[0].length, K = maxCat;
    final th = quad.nodes, w = quad.weights;
    final X = List.generate(N, (_) => List<int>.filled(J, 0));
    final M = List.generate(N, (_) => List<bool>.filled(J, false));
    for (int i = 0; i < N; i++) {
      if (raw[i].length != J) throw ArgumentError('All rows must have equal length');
      for (int j = 0; j < J; j++) {
        final v = raw[i][j];
        if (v == null || (v is double && v.isNaN)) {
          M[i][j] = false;
        } else {
          final d = v.toInt();
          if (d < 0 || d > K) throw ArgumentError('Values must be 0..$K or null');
          M[i][j] = true;
          X[i][j] = d;
        }
      }
    }

    final b = List<double>.filled(J, 0.0);
    final delta = List.generate(J, (_) => List<double>.filled(K + 1, 0.0));
    for (int j = 0; j < J; j++) {
      delta[j][0] = 0.0;
    }

    double prevLL = -double.infinity;
    int it = 0;
    for (it = 1; it <= maxIter; it++) {
      final gamma = List.generate(N, (_) => List<double>.filled(th.length, 0.0));
      double currLL = 0.0;
      for (int i = 0; i < N; i++) {
        final logs = List<double>.filled(th.length, 0.0);
        for (int m = 0; m < th.length; m++) {
          double s = 0.0;
          for (int j = 0; j < J; j++) {
            if (!M[i][j]) continue;
            final p = _pk(th[m], b[j], delta[j]);
            s += math.log(clamp01(p[X[i][j]]));
          }
          logs[m] = s;
        }
        final lse = IrtMath.logSumExp(logs, w);
        currLL += lse;
        for (int m = 0; m < th.length; m++) {
          gamma[i][m] = w[m] * math.exp(logs[m] - lse);
        }
      }

      // update b
      for (int j = 0; j < J; j++) {
        for (int rep = 0; rep < 20; rep++) {
          double g = 0.0, H = ridge;
          for (int i = 0; i < N; i++) {
            if (!M[i][j]) continue;
            for (int m = 0; m < th.length; m++) {
              final p = _pk(th[m], b[j], delta[j]);
              double Ex = 0.0, Ex2 = 0.0;
              for (int k = 0; k <= K; k++) {
                Ex += k * p[k];
                Ex2 += k * k * p[k];
              }
              final ind = X[i][j];
              g += gamma[i][m] * (ind - Ex);
              H += gamma[i][m] * (Ex2 - Ex * Ex) + ridge;
            }
          }
          final step = g / H;
          if (step.abs() < 1e-7) break;
          b[j] += stepDamping * step;
        }
      }

      // update deltas per item
      for (int j = 0; j < J; j++) {
        for (int sIdx = 1; sIdx <= K; sIdx++) {
          for (int rep = 0; rep < 15; rep++) {
            double g = 0.0, H = ridge;
            for (int i = 0; i < N; i++) {
              if (!M[i][j]) continue;
              for (int m = 0; m < th.length; m++) {
                final p = _pk(th[m], b[j], delta[j]);
                final ind = (X[i][j] >= sIdx) ? 1.0 : 0.0;
                final Es = p.sublist(sIdx).fold<double>(0.0, (a, c) => a + c);
                g += gamma[i][m] * (ind - Es);
                H += gamma[i][m] * (Es * (1 - Es)) + ridge;
              }
            }
            final step = g / H;
            if (step.abs() < 1e-7) break;
            delta[j][sIdx] += stepDamping * step;
          }
          final meanD = delta[j].sublist(1).reduce((x, y) => x + y) / K;
          for (int s2 = 1; s2 <= K; s2++) delta[j][s2] -= meanD;
        }
      }

      final meanB = b.reduce((x, y) => x + y) / J;
      for (int j = 0; j < J; j++) b[j] -= meanB;

      if ((currLL - prevLL).abs() < tol) {
        prevLL = currLL;
        break;
      }
      prevLL = currLL;
    }
    return PcmResult(b: b, delta: delta, iterations: it, loglik: prevLL);
  }
}

// =============================================================
// DIF – Mantel–Haenszel for dichotomous items
// =============================================================
class DifTools {
  static DifMhResult mantelHaenszel({
    required List<List<num?>> X,
    required List<int> group, // 0 = reference, 1 = focal
    required List<int> totalScore,
    required int itemIndex,
  }) {
    final N = X.length;
    if (N == 0) throw ArgumentError('Empty X');
    final J = X[0].length;
    if (itemIndex < 0 || itemIndex >= J) {
      throw ArgumentError('itemIndex out of range');
    }
    if (group.length != N || totalScore.length != N) {
      throw ArgumentError('group/totalScore length must equal number of persons');
    }

    final strata = <int, List<int>>{};
    for (int i = 0; i < N; i++) {
      strata.putIfAbsent(totalScore[i], () => <int>[]).add(i);
    }

    double num = 0.0, den = 0.0; // for alphaMH
    double numChi = 0.0, denChi = 0.0; // for chi-square

    strata.forEach((_, idx) {
      int A = 0, B = 0, C = 0, D = 0; // 2x2 counts
      for (final i in idx) {
        final v = X[i][itemIndex];
        if (v == null || (v is double && v.isNaN)) continue;
        final x = v.toInt();
        final g = group[i];
        if (g == 1 && x == 1) {
          A++;
        } else if (g == 1 && x == 0) {
          B++;
        } else if (g == 0 && x == 1) {
          C++;
        } else if (g == 0 && x == 0) {
          D++;
        }
      }
      final n = A + B + C + D;
      if (n == 0) return;
      num += (A * D) / n.toDouble();
      den += (B * C) / n.toDouble();
      // Expected A
      final r1 = A + B;
      final c1 = A + C;
      final E = (r1 * c1) / n.toDouble();
      final Var = (r1 * (n - r1) * c1 * (n - c1)) /
          (n.toDouble() * n.toDouble() * (n - 1 + 1e-9));
      numChi += (A - E);
      denChi += Var;
    });

    final alpha = den == 0.0 ? double.infinity : (num / den);
    final delta = alpha.isInfinite
        ? (alpha.isNegative ? double.negativeInfinity : double.infinity)
        : -2.35 * math.log(alpha);

    final chi2 = denChi <= 0 ? 0.0 : (numChi * numChi) / denChi; // df=1
    final p = IrtMath.erfc(math.sqrt(chi2) / math.sqrt(2.0));

    return DifMhResult(alphaMH: alpha, deltaMH: delta, chi2: chi2, p: p);
  }
}

// =============================================================
// Simulation helpers
// =============================================================
class IrtSim {
  static List<double> _normVec(int n, {int? seed}) {
    final rng = seed == null ? math.Random() : math.Random(seed);
    final out = List<double>.filled(n, 0.0);
    for (int i = 0; i < n; i++) {
      final u1 = clamp01(rng.nextDouble());
      final u2 = clamp01(rng.nextDouble());
      out[i] = math.sqrt(-2.0 * math.log(u1)) * math.cos(2 * math.pi * u2);
    }
    return out;
  }

  static List<List<num?>> raschResponses({
    required int persons,
    required List<double> b,
    double missingRate = 0.0,
    int? seed,
  }) {
    final rng = seed == null ? math.Random() : math.Random(seed);
    final th = _normVec(persons, seed: seed);
    final N = persons, J = b.length;
    final X = List.generate(N, (_) => List<num?>.filled(J, null, growable: false));
    double sig(double x) => 1.0 / (1.0 + math.exp(-x));
    for (int i = 0; i < N; i++) {
      for (int j = 0; j < J; j++) {
        final p = sig(th[i] - b[j]);
        final u = rng.nextDouble();
        final x = u < p ? 1 : 0;
        if (rng.nextDouble() < missingRate) {
          X[i][j] = null;
        } else {
          X[i][j] = x;
        }
      }
    }
    return X;
  }
}

// =============================================================
// Demo / Quickstart (CLI)
// =============================================================
void main() {
  // --- Rasch 1PL quick demo
  final quad = Quad.denseGrid(nPoints: 121);
  final rasch = RaschEM(quad: quad, verbose: true);
  final trueB = [-1.0, -0.3, 0.0, 0.4, 1.2];
  final X = IrtSim.raschResponses(persons: 400, b: trueB, missingRate: 0.05, seed: 7);
  final res = rasch.fit(X);
  // ignore: avoid_print
  print('Rasch EM iter=${res.iterations} LL=${res.loglik.toStringAsFixed(3)} b≈${res.b.map((e)=>e.toStringAsFixed(2)).toList()}');

  // --- 2PL demo (same X)
  final irt2 = IrtDichoEM(quad: quad, model: DichoModel.twoPL, verbose: false);
  final dres = irt2.fit(X);
  print('2PL: a≈${dres.a.map((e)=>e.toStringAsFixed(2)).toList()} b≈${dres.b.map((e)=>e.toStringAsFixed(2)).toList()}');

  // --- DIF (MH) demo with fake grouping and raw scores
  final group = List<int>.generate(X.length, (i) => i % 2); // 0/1 groups
  final rawScore = List<int>.generate(
    X.length,
    (i) => X[i]
        .where((v) => v != null && !(v is double && v.isNaN))
        .fold<int>(0, (a, v) => a + (v!.toInt())),
  );
  final dif = DifTools.mantelHaenszel(X: X, group: group, totalScore: rawScore, itemIndex: 2);
  print('DIF MH for item 2: alpha=${dif.alphaMH.toStringAsFixed(3)} delta=${dif.deltaMH.toStringAsFixed(3)} chi2=${dif.chi2.toStringAsFixed(3)} p=${dif.p.toStringAsExponential(2)}');

  // Not: Polytomous (RSM/PCM) test etmek için 0..K puanlı veri gerekir.
}
