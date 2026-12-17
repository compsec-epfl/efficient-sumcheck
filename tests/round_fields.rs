//! Compare protocol outputs against direct polynomial evaluations.
use core::ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use effsc::field::SumcheckField;
use effsc::proof::SumcheckError;
use effsc::sumcheck_prover::encode_round;
use effsc::transcript::VerifierTranscript;
use effsc::verifier::sumcheck_verify;

// Polynomial basis modulo X^128 + X^7 + X^2 + X + 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Binary(u128);

impl Add for Binary {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self(self.0 ^ rhs.0)
    }
}
impl Sub for Binary {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        self + rhs
    }
}
impl Neg for Binary {
    type Output = Self;
    fn neg(self) -> Self {
        self
    }
}
impl Mul for Binary {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        let (mut a, mut b, mut product) = (self.0, rhs.0, 0);
        while b != 0 {
            if b & 1 != 0 {
                product ^= a;
            }
            a = (a << 1) ^ (if a >> 127 != 0 { 0x87 } else { 0 });
            b >>= 1;
        }
        Self(product)
    }
}
macro_rules! assign {
    ($tr:ident, $f:ident, $op:tt) => {
        impl $tr for Binary {
            fn $f(&mut self, rhs: Self) { *self = *self $op rhs; }
        }
    }
}
assign!(AddAssign, add_assign, +);
assign!(SubAssign, sub_assign, -);
assign!(MulAssign, mul_assign, *);
impl core::iter::Sum for Binary {
    fn sum<I: Iterator<Item = Self>>(it: I) -> Self {
        it.fold(Self::ZERO, Add::add)
    }
}
impl SumcheckField for Binary {
    const ZERO: Self = Self(0);
    const ONE: Self = Self(1);
    fn from_u64(val: u64) -> Self {
        Self((val & 1) as u128)
    }
    fn inverse(&self) -> Option<Self> {
        if self == &Self::ZERO {
            return None;
        }
        let mut x = *self;
        for _ in 1..127 {
            x = x * x * *self;
        }
        Some(x * x)
    }
}

struct Round<F>(std::vec::IntoIter<F>, F);
impl<F: Copy> VerifierTranscript<F> for Round<F> {
    type Error = ();
    fn receive(&mut self) -> Result<F, ()> {
        self.0.next().ok_or(())
    }
    fn challenge(&mut self) -> F {
        self.1
    }
}

#[test]
fn binary_rounds_match_direct_evaluation() {
    let r = Binary((1 << 127) | 37);
    for d in 0..=8 {
        let coeffs: Vec<_> = (0..=d).map(|i| Binary((3 * i + 7) as u128)).collect();
        let claim = coeffs[0] + coeffs.iter().copied().sum::<Binary>();
        let mut tr = Round(encode_round(&coeffs).into_iter(), r);
        let result = sumcheck_verify(claim, d, 1, &mut tr, |_, _| Ok(())).unwrap();
        let mut power = Binary::ONE;
        let mut expected = Binary::ZERO;
        for c in coeffs {
            expected += c * power;
            power *= r;
        }
        assert_eq!(result.final_claim, expected, "degree {d}");
        assert_eq!(tr.0.next(), None);
    }
    let mut tr = Round(vec![Binary(7)].into_iter(), r);
    assert_eq!(
        sumcheck_verify(Binary::ONE, 0, 1, &mut tr, |_, _| Ok(())).unwrap_err(),
        SumcheckError::ConsistencyCheck { round: 0 }
    );
}

#[test]
fn binary_gkr_reduces_to_gate_and_witness_evaluations() {
    use effsc::provers::gkr::GkrProver;
    use effsc::sumcheck_prover::SumcheckProver;
    let add = [Binary(21), Binary(43), Binary(28), Binary(33)];
    let mult = [Binary(52), Binary(19), Binary(27), Binary(39)];
    let w = [Binary(17), Binary(23)];
    let mut claim = Binary::ZERO;
    for i in 0..4 {
        let (b, c) = (w[i / 2], w[i % 2]);
        claim += add[i] * (b + c) + mult[i] * b * c;
    }
    let mut gkr = GkrProver::new(add.to_vec(), mult.to_vec(), w.to_vec());
    let (b, c) = (Binary((1 << 127) | 3), Binary(35));
    let mut prev = None;
    for r in [b, c] {
        let mut tr = Round(gkr.round(prev).into_iter(), r);
        claim = sumcheck_verify(claim, 2, 1, &mut tr, |_, _| Ok(()))
            .unwrap()
            .final_claim;
        prev = Some(r);
    }
    gkr.finalize(c);
    let line = |a: Binary, z: Binary, t: Binary| a + (z - a) * t;
    let gate = |v: [Binary; 4]| line(line(v[0], v[2], b), line(v[1], v[3], b), c);
    let (wb, wc) = (line(w[0], w[1], b), line(w[0], w[1], c));
    assert_eq!(claim, gate(add) * (wb + wc) + gate(mult) * wb * wc);
    assert_eq!(gkr.final_value(), claim);
    assert_eq!(gkr.claimed_w_values(), (wb, wc));
}

#[cfg(feature = "arkworks")]
#[test]
fn coefficient_provers_respect_user_evaluator() {
    use effsc::coefficient_sumcheck::RoundPolyEvaluator;
    use effsc::provers::{coefficient::CoefficientProver, coefficient_lsb::CoefficientProverLSB};
    use effsc::sumcheck_prover::SumcheckProver;
    use effsc::tests::F19;

    // g(y) = 3 + 2y (or 3 + 2y + y³).
    struct Polynomial(usize);
    impl RoundPolyEvaluator<F19> for Polynomial {
        fn degree(&self) -> usize {
            self.0
        }
        fn accumulate_pair(&self, out: &mut [F19], _: &[(&[F19], &[F19])], pairs: &[(F19, F19)]) {
            let (a, b) = pairs[0];
            let slope = b - a;
            out[0] += F19::from(3) + a + a;
            out[1] += slope + slope;
            if self.0 == 3 {
                out[0] += a * a * a;
                out[1] += F19::from(3) * a * a * slope;
                out[2] += F19::from(3) * a * slope * slope;
                out[3] += slope * slope * slope;
            }
        }
    }
    let (a, b, r) = (F19::from(3), F19::from(9), F19::from(8));
    for d in [1, 3] {
        let eval = Polynomial(d);
        let direct = |x: F19| F19::from(3) + x + x + if d == 3 { x * x * x } else { F19::ZERO };
        let mut msb = CoefficientProver::new(&eval, vec![], vec![vec![a, b]]);
        let mut lsb = CoefficientProverLSB::new(&eval, vec![], vec![vec![a, b]]);
        for prover in [&mut msb as &mut dyn SumcheckProver<F19>, &mut lsb] {
            let wire = prover.round(None);
            if d == 3 {
                assert_eq!(wire[2], direct(a + F19::from(2) * (b - a)));
            }
            let mut tr = Round(wire.into_iter(), r);
            let reduced =
                sumcheck_verify(direct(a) + direct(b), d, 1, &mut tr, |_, _| Ok(())).unwrap();
            prover.finalize(r);
            assert_eq!(reduced.final_claim, direct(a + r * (b - a)));
            assert_eq!(prover.final_value(), reduced.final_claim);
        }
    }
}

#[cfg(feature = "arkworks")]
#[test]
fn wire_switches_at_first_repeated_node() {
    use effsc::polynomial::BarycentricWeights;
    use effsc::tests::F19;
    for d in [18, 19, 20] {
        let coeffs: Vec<_> = (0..=d).map(|i| F19::from(i as u64 + 3)).collect();
        let direct = |x: F19| coeffs.iter().rev().fold(F19::ZERO, |sum, &c| sum * x + c);
        let wire = encode_round(&coeffs);
        assert_eq!(BarycentricWeights::<F19>::try_new(d - 1).is_some(), d <= 19);
        if d <= 19 {
            for (i, &value) in wire.iter().enumerate().skip(2) {
                assert_eq!(value, direct(F19::from(i as u64)));
            }
        } else {
            assert_eq!(wire[2..], coeffs[2..d]);
        }
        for i in 0..19 {
            let r = F19::from(i);
            let mut tr = Round(wire.clone().into_iter(), r);
            let result = sumcheck_verify(
                direct(F19::ZERO) + direct(F19::ONE),
                d,
                1,
                &mut tr,
                |_, _| Ok(()),
            )
            .unwrap();
            assert_eq!(result.final_claim, direct(r));
        }
    }
}
