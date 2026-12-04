//! Fixed DY audit: no shadow action is executed. `clock` executes the competing policies.
use super::*;
pub mod clock;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Disagreement {
    path: usize, ordinal: usize, runner: bool, blind_exact: bool, deferred: bool,
    exact: [i32; 2], quant: [i32; 2],
}

#[derive(Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Sample {
    paths: Vec<PathReport>, menus: u64, first_draws: u64, runner_draws: u64,
    first_deferred: u64, runner_deferred: u64, first_wrong: u64, runner_wrong: u64,
    blind_exact: u64, blind_wrong: u64, rank_aware_wrong: u64,
    disagreements: Vec<Disagreement>,
}

// Same ordinal as DY's move and Select streams, but neither half of their event.
fn blind_exact(key: u64, ordinal: usize) -> bool {
    let addr = (key ^ 0xc923_6163_bac5_7a41).wrapping_add((ordinal as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    mix(addr) < u64::MAX / 6
}

impl Sample {
    fn observe(&mut self, d: Disagreement) {
        self.menus += 1;
        self.blind_exact += u64::from(d.blind_exact);
        let rank = usize::from(d.runner);
        let wrong = d.exact[rank] != d.quant[rank];
        if d.runner {
            self.runner_draws += 1;
            self.runner_deferred += u64::from(d.deferred);
            self.runner_wrong += u64::from(wrong);
        } else {
            self.first_draws += 1;
            self.first_deferred += u64::from(d.deferred);
            self.first_wrong += u64::from(wrong);
            self.rank_aware_wrong += u64::from(wrong);
        }
        if wrong {
            self.blind_wrong += u64::from(!d.blind_exact);
            self.disagreements.push(d);
        }
    }
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, hold: Option<usize>, nn: &NnGuidance<'_>) -> R<Sample> {
    let _hold = AutoDeckHoldGuard::set(hold);
    reset_picks(tape);
    let mut original = DirectPath.start(root);
    let legal = checked_menu(&mut original, public)?;
    let mut ws: [PolicyWorkspace; WIDTH] = std::array::from_fn(|_| PolicyWorkspace::default());
    let mut prefix = Some(Sha256::new());
    let opening = if legal.len() == 1 { [legal[0]; 2] } else {
        scalar(nn, &mut original, &legal, &mut ws[0], &mut prefix)?
    };
    if !original.unsupported.is_empty() { return Err("unsupported masked root inference".into()); }
    drop(original);

    let mut book = Book::new(None);
    let mut sample = Sample { paths: Vec::with_capacity(PATHS / 2), ..Sample::default() };
    let mut shadow = PolicyWorkspace::default();
    let mut path = Path::default();
    for id in (0..PATHS).step_by(2) {
        path.begin(id, tape, &prefix);
        let mut b = DirectPath.start(root);
        path.step(&mut b, opening, &mut book)?;
        while path.open {
            path.drain(&mut b, &mut book)?;
            if !path.open { break; }
            let ordinal = path.commands.len();
            let runner = requested_rank(id, event(path.key, ordinal).0) == 1;
            let blind_exact = blind_exact(path.key, ordinal);
            let exact = scalar(nn, &mut b, &path.menu, &mut ws[id % WIDTH], &mut path.hash)?;
            let (quant, deferred) = nn.net.probe_rank_quant(nn.vocab, &mut b, &path.menu, &mut shadow)
                .ok_or_else(|| format!("quant inference rejected path {id} command {ordinal}"))?;
            sample.observe(Disagreement { path: id, ordinal, runner, blind_exact, deferred, exact, quant });
            path.step(&mut b, exact, &mut book)?;
        }
    }
    if book.lines.len() != PATHS / 2 || book.rollouts != book.lines.len() as u64 || book.completed != book.rollouts {
        return Err("incomplete DY even path set".into());
    }
    for line in book.lines {
        audit(root, &legal, &line, None)?;
        let digest = line.digest.ok_or("missing fixed bid/command witness")?;
        sample.paths.push(PathReport { id: line.id, commands: line.commands.len(), score: line.rank.score,
            prompts: line.commands.iter().map(|c| c.selects.len()).sum(), witness: format!("{digest:x}") });
    }
    Ok(sample)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_only_executed_rank_and_actual_control_rescues() {
        let mut s = Sample::default();
        for (ordinal, (runner, blind_exact, deferred, quant)) in [
            (false, false, false, [4, 3]), // wrong runner not requested
            (true, true, false, [4, 3]),   // both selective controls rescue
            (true, false, false, [4, 3]),  // only rank-aware rescues
            (false, false, true, [2, 4]),  // deferral alone does not certify agreement
            (true, true, true, [3, 2]),    // wrong first not requested
        ].into_iter().enumerate() {
            s.observe(Disagreement { path: 2, ordinal: ordinal + 1, runner, blind_exact, deferred,
                exact: [4, 2], quant });
        }
        assert_eq!((s.menus, s.first_draws, s.runner_draws), (5, 2, 3));
        assert_eq!((s.first_deferred, s.runner_deferred, s.blind_exact), (1, 1, 2));
        assert_eq!((s.first_wrong, s.runner_wrong, s.blind_wrong, s.rank_aware_wrong), (1, 2, 2, 1));
        assert_eq!(s.disagreements.iter().map(|d| d.ordinal).collect::<Vec<_>>(), [2, 3, 4]);
    }
}
