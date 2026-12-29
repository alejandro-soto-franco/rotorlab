//! Emit exact signed basis-composition observations for an independent checker.
use rotorlab_ga::{Algebra, Multivector, pga2::Pga2, pga3::Pga3, pga4::Pga4};

fn basis<A: Algebra<Scalar = f32>>(i: usize) -> Multivector<A> {
    let mut v = Multivector::zero();
    v.set(i, 1.0);
    v
}

fn emit<A: Algebra<Scalar = f32>>() {
    for i in 0..A::N_BLADES {
        let a = basis::<A>(i);
        for j in 0..A::N_BLADES {
            let b = basis::<A>(j);
            let blade = i ^ j;
            let g = a.geometric(&b);
            let l = a.left_contract(&b);
            let r = a.right_contract(&b);
            let d = a.inner(&b);
            let w = a.outer(&b);
            for k in 0..A::N_BLADES {
                if k != blade {
                    assert_eq!([g.get(k), l.get(k), r.get(k), d.get(k), w.get(k)], [0.0; 5]);
                }
            }
            let vals = [
                g.get(blade),
                l.get(blade),
                r.get(blade),
                d.get(blade),
                w.get(blade),
            ];
            assert!(vals.iter().all(|&v| v == 0.0 || v == 1.0 || v == -1.0));
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                A::DIM,
                i,
                j,
                blade,
                vals[0] as i32,
                vals[1] as i32,
                vals[2] as i32,
                vals[3] as i32,
                vals[4] as i32
            );
        }
    }
}

fn main() {
    println!("dim\ta\tb\tblade\tgeometric\tleft\tright\tinner\touter");
    emit::<Pga2>();
    emit::<Pga3>();
    emit::<Pga4>();
}
