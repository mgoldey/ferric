use super::LastScf;
use ferric_core::mol::Molecule;

fn water() -> Molecule {
    Molecule::parse_xyz(
        "3\n\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n",
        0,
        1,
    )
    .unwrap()
}

#[test]
fn reused_only_at_the_bitwise_identical_geometry() {
    let mol = water();
    assert_eq!(LastScf::<u32>::default().take_for(&mol), None);

    let mut last = LastScf::<u32>::default();
    last.record(&mol, &7);
    assert_eq!(last.take_for(&mol), Some(7));

    // One ulp on one coordinate is a different geometry: re-solve.
    let mut moved = mol.clone();
    moved.atoms[1].y = f64::from_bits(moved.atoms[1].y.to_bits() + 1);
    let mut last = LastScf::<u32>::default();
    last.record(&mol, &7);
    assert_eq!(last.take_for(&moved), None);

    // The LATEST record wins (the optimizer's last evaluation).
    let mut last = LastScf::<u32>::default();
    last.record(&moved, &1);
    last.record(&mol, &2);
    assert_eq!(last.take_for(&mol), Some(2));
}
