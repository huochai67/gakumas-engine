//! Fixed-work literal-prefix experiment. Only the kernel and its native setup/cleanup
//! belong to the search clock; replays, witness binding and reporting do not.
use super::*;

mod grouped;
pub mod repair_clock;

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Schedule { Serial, Fused, Grouped }

impl Schedule {
    const ALL: [Self; 3] = [Self::Serial, Self::Fused, Self::Grouped];
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Witness { method: Schedule, verify_commands: usize, verify_prompts: usize }

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct Timing {
    method: Schedule, search_ms: f64, verify_ms: f64, verify_commands: usize, verify_prompts: usize,
    winning_id: usize, score: i32, logical_steps: u64, logical_multi: u64,
    #[serde(flatten)]
    work: grouped::Work,
}

#[derive(serde::Serialize)]
pub struct Sample {
    legal: Vec<i32>, paths: Vec<PathReport>, witnesses: Vec<Witness>, rounds: [Vec<Timing>; 2],
}

struct Search { legal: Vec<i32>, book: Book, work: grouped::Work, winning_id: usize }

fn kernel(root: &Engine, public: &[i32], tape: u32, hold: Option<usize>, nn: &NnGuidance<'_>,
          method: Schedule, witness: bool) -> R<Search> {
    if !nn.net.has_adv_head || !nn.net.supports_four_policy() {
        return Err("coalescence needs the exact native four-state GKNet-v2 teacher".into());
    }
    let _hold = AutoDeckHoldGuard::set(hold);
    reset_picks(tape);
    let mut original = DirectPath.start(root);
    let legal = checked_menu(&mut original, public)?;
    let mut book = Book::new(None);
    let mut ws = std::array::from_fn(|_| PolicyWorkspace::default());
    let mut prefix = witness.then(Sha256::new);
    let opening = if legal.len() == 1 { [legal[0]; 2] } else {
        scalar(nn, &mut original, &legal, &mut ws[0], &mut prefix)?
    };
    if !original.unsupported.is_empty() { return Err("unsupported masked root inference".into()); }
    drop(original);
    let work = match method {
        Schedule::Grouped => grouped::play(root, tape, nn, opening, &prefix, &mut ws, &mut book)?,
        Schedule::Serial | Schedule::Fused => {
            if method == Schedule::Serial {
                play::<1>(root, tape, Method::Serial, nn, opening, &prefix, &mut ws, &mut book)?;
            } else {
                play::<WIDTH>(root, tape, Method::Fused, nn, opening, &prefix, &mut ws, &mut book)?;
            }
            grouped::Work { physical_steps: book.steps, physical_scalar_menus: book.scalar,
                physical_fused_menus: book.fused, ..Default::default() }
        }
    };
    let winner = book.lines.iter().reduce(|a, b| if improves(b.rank, b.id, a) { b } else { a })
        .ok_or("no completed coalescence line")?;
    let winning_id = winner.id;
    Ok(Search { legal, book, work, winning_id }) // ws and all kernel scratch drop before return
}

fn index(search: &mut Search) -> R {
    let book = &mut search.book;
    book.lines.sort_unstable_by_key(|line| line.id);
    if book.completed != PATHS as u64 || book.rollouts != PATHS as u64 || book.lines.len() != PATHS
        || !book.lines.iter().enumerate().all(|(id, line)| id == line.id) {
        return Err("coalescence: incomplete named path set".into());
    }
    Ok(())
}

fn bind_line(line: &Terminal, original: &Terminal, witness: bool) -> R {
    if line.id != original.id || line.rank != original.rank || line.commands.len() != original.commands.len()
        || !line.commands.iter().zip(&original.commands).all(|(a,b)| a.action == b.action && a.selects == b.selects)
        || original.digest.is_none() || (if witness { line.digest != original.digest } else { line.digest.is_some() }) {
        return Err(format!("coalescence: literal route or witness mismatch for path {}", original.id));
    }
    Ok(())
}

fn bind(search: &Search, canonical: &Search, witness: bool) -> R {
    if search.legal != canonical.legal || search.winning_id != canonical.winning_id
        || search.book.steps != canonical.book.steps
        || search.book.scalar + search.book.fused != canonical.book.scalar + canonical.book.fused {
        return Err("coalescence: root, winner or logical work differs".into());
    }
    // Both books have passed index(), so zip cannot truncate an incomplete arm.
    for (line, original) in search.book.lines.iter().zip(&canonical.book.lines) {
        bind_line(line, original, witness)?;
    }
    Ok(())
}

fn prompts(line: &Terminal) -> usize { line.commands.iter().map(|c| c.selects.len()).sum() }

fn witness_pass(root: &Engine, search: &Search, method: Schedule, hold: Option<usize>) -> R<Witness> {
    let _hold = AutoDeckHoldGuard::set(hold);
    let mut verify_commands = 0;
    let mut verify_prompts = 0;
    for line in &search.book.lines {
        audit(root, &search.legal, line, None)?;
        if line.digest.is_none() { return Err(format!("missing DY witness for path {}", line.id)); }
        verify_commands += line.commands.len();
        verify_prompts += prompts(line);
    }
    if search.book.steps != verify_commands as u64 { return Err("coalescence: logical step mismatch".into()); }
    Ok(Witness { method, verify_commands, verify_prompts })
}

pub fn measure(root: &Engine, public: &[i32], tape: u32, order: u8, hold: Option<usize>,
               nn: &NnGuidance<'_>) -> R<Sample> {
    let mut witnesses = Vec::with_capacity(3);
    let mut expected = [grouped::Work::default(); 3];
    let mut canonical = None;
    for (i, method) in Schedule::ALL.into_iter().enumerate() {
        let mut search = kernel(root, public, tape, hold, nn, method, true)?;
        index(&mut search)?;
        witnesses.push(witness_pass(root, &search, method, hold)?);
        expected[i] = search.work;
        if let Some(first) = &canonical { bind(&search, first, true)?; }
        else { canonical = Some(search); }
    }
    let canonical = canonical.expect("serial witness");
    let paths = canonical.book.lines.iter().map(|line| PathReport {
        id: line.id, score: line.rank.score, commands: line.commands.len(), prompts: prompts(line),
        witness: format!("{:x}", line.digest.as_ref().expect("validated witness")),
    }).collect();

    let mut rounds = std::array::from_fn(|_| Vec::with_capacity(3));
    let mut sequence = [0, 1, 2];
    sequence.rotate_left(usize::from(order) % 3);
    for round in &mut rounds {
        for i in sequence {
            let method = Schedule::ALL[i];
            let start = Instant::now();
            let mut search = kernel(root, public, tape, hold, nn, method, false)?;
            let search_ms = start.elapsed().as_secs_f64() * 1000.0;
            index(&mut search)?;
            bind(&search, &canonical, false)?;
            if search.work != expected[i] { return Err(format!("{method:?}: physical work differs from witness")); }
            let winner = &search.book.lines[search.winning_id];
            let verify = Instant::now();
            {
                let _hold = AutoDeckHoldGuard::set(hold);
                audit(root, &search.legal, winner, None)?;
            }
            let verify_ms = verify.elapsed().as_secs_f64() * 1000.0;
            round.push(Timing { method, search_ms, verify_ms, verify_commands: winner.commands.len(),
                verify_prompts: prompts(winner), winning_id: winner.id, score: winner.rank.score,
                logical_steps: search.book.steps, logical_multi: search.book.scalar + search.book.fused,
                work: search.work });
        }
        sequence.reverse();
    }
    Ok(Sample { legal: canonical.legal, paths, witnesses, rounds })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(witness: bool) -> Terminal {
        Terminal { id: 3, rank: LineRank::MIN, commands: vec![RecordedCommand {
            action: 9, selects: vec![vec![1, 2], vec![]],
        }], digest: witness.then(|| Sha256::digest(b"witness")) }
    }

    #[test]
    fn binding_checks_literal_evidence_beyond_digest_or_score() {
        let original = line(true);
        let mut other = line(true);
        assert!(bind_line(&other, &original, true).is_ok());
        other.commands[0].selects[0].reverse();
        assert!(bind_line(&other, &original, true).is_err());
        let mut timed = line(false);
        assert!(bind_line(&timed, &original, false).is_ok());
        timed.rank.stamina += 1;
        assert!(bind_line(&timed, &original, false).is_err());
        assert!(bind_line(&original, &original, false).is_err());
        assert!(bind_line(&line(false), &original, true).is_err());
    }
}
