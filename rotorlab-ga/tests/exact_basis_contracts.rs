//! Independent integer word reduction for every basis pair of each shipped PGA.
use rotorlab_ga::{Algebra, Multivector, pga2::Pga2, pga3::Pga3, pga4::Pga4};

fn word_product(a: usize, b: usize, metric: &[i8]) -> (i32, usize) {
    let mut word: Vec<_> = [a, b]
        .into_iter()
        .flat_map(|mask| (0..metric.len()).filter(move |&i| mask & (1 << i) != 0))
        .collect();
    let mut sign = 1;
    loop {
        if let Some(i) = word.windows(2).position(|p| p[0] > p[1]) {
            word.swap(i, i + 1);
            sign = -sign;
        } else if let Some(i) = word.windows(2).position(|p| p[0] == p[1]) {
            sign *= i32::from(metric[word[i]]);
            word.drain(i..i + 2);
        } else {
            break;
        }
    }
    (sign, word.into_iter().fold(0, |mask, i| mask | (1 << i)))
}

fn basis<A: Algebra<Scalar = f32>>(i: usize) -> Multivector<A> {
    let mut v = Multivector::zero();
    v.set(i, 1.0);
    v
}

fn compare<A: Algebra<Scalar = f32>>(v: Multivector<A>, sign: i32, blade: usize) {
    for k in 0..A::N_BLADES {
        assert_eq!(v.get(k), if k == blade { sign as f32 } else { 0.0 });
    }
}

fn check<A: Algebra<Scalar = f32>>() {
    for i in 0..A::N_BLADES {
        let a = basis::<A>(i);
        let full = A::N_BLADES - 1;
        let grade_i = i.count_ones();
        compare(a.outer(&a.dual()), 1, full);
        compare(a.undual().outer(&a), 1, full);
        compare(a.dual().undual(), 1, i);
        compare(a.undual().dual(), 1, i);
        for j in 0..A::N_BLADES {
            let b = basis::<A>(j);
            let grade_j = j.count_ones();
            let (sign, blade) = word_product(i, j, A::METRIC);
            compare(a.geometric(&b), sign, blade);
            compare(a.outer(&b), if i & j == 0 { sign } else { 0 }, blade);
            let select = blade.count_ones() == grade_i.abs_diff(grade_j);
            compare(a.inner(&b), if select { sign } else { 0 }, blade);
            compare(
                a.left_contract(&b),
                if select && grade_i <= grade_j {
                    sign
                } else {
                    0
                },
                blade,
            );
            compare(
                a.right_contract(&b),
                if select && grade_i >= grade_j {
                    sign
                } else {
                    0
                },
                blade,
            );
        }
    }
}

#[test]
fn pga2_basis_contracts() {
    check::<Pga2>();
}
#[test]
fn pga3_basis_contracts() {
    check::<Pga3>();
}
#[test]
fn pga4_basis_contracts() {
    check::<Pga4>();
}
