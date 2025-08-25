import 'package:test/test.dart';
import '../dart_irt.dart';

void main() {
  group('RaschEM', () {
    test('fits and returns mean-zero difficulties', () {
      final rasch = RaschEM();
      final trueB = [-1.0, 0.0, 1.0];
      final X = IrtSim.raschResponses(persons: 200, b: trueB, seed: 123);

      final res = rasch.fit(X);
      expect(res.b.length, equals(3));
      expect(res.thetaEap.length, equals(200));

      final meanB = res.b.reduce((a, b) => a + b) / res.b.length;
      expect(meanB.abs() < 0.25, isTrue);
    });
  });

  group('IrtDichoEM simple 2PL', () {
    test('produces positive a and same length b', () {
      final irt2 = IrtDichoEM();
      final X = IrtSim.raschResponses(persons: 150, b: [-0.5, 0.0, 1.0], seed: 77);
      final res = irt2.fit(X);

      expect(res.a.length, equals(3));
      expect(res.b.length, equals(3));
      for (final ai in res.a) {
        expect(ai > 0, isTrue);
      }
    });
  });
}
