use super::grow_modifier;
use crate::*;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

// A variant points at interned grow IDs (including unresolved pack references).
// Each path's variants exist only once, in source order, across all cards and upgrades.
struct Variant {
    cost: usize,
    grows: Box<[usize]>,
}
struct Grow {
    name: Arc<str>,
    modifier: Cell,
    unknown_customization: bool,
}
pub(super) struct GrowCatalog {
    by_id: HashMap<Arc<str>, usize>,
    grows: Vec<Grow>,
    paths: Vec<Vec<Variant>>,
}
pub(super) struct Profile {
    paths: Box<[usize]>,
    slots: Box<[OnceLock<Cell>]>,
    no_match: Cell,
}
impl GrowCatalog {
    pub(super) fn import<'a>(
        rules: &[Cell],
        custom: &'a [Cell],
    ) -> (Self, HashMap<&'a str, usize>) {
        // Path 0 is the empty variant list for a missing path reference.
        let mut out = Self {
            by_id: HashMap::new(),
            grows: Vec::new(),
            paths: vec![Vec::new()],
        };
        for row in rules {
            let index = out.intern(s(&row["id"]));
            let modifier = grow_modifier(row);
            let ty = s(&modifier["growType"]).to_ascii_lowercase();
            let known = [
                "aggressiveadd",
                "blockadd",
                "lessonadd",
                "effectadd",
                "costpenetrate",
                "staminaconsumption",
            ]
            .iter()
            .any(|&k| ty.contains(k));
            let grow = &mut out.grows[index];
            grow.modifier = modifier;
            grow.unknown_customization = !known;
        }
        let mut paths = HashMap::new();
        for row in custom {
            let cost = n(&row["customizeCount"]);
            if cost <= 0 {
                continue;
            }
            let path = *paths.entry(s(&row["id"])).or_insert_with(|| {
                let i = out.paths.len();
                out.paths.push(Vec::new());
                i
            });
            let grows = refs(&row["produceCardGrowEffectIds"], "id")
                .into_iter()
                .map(|id| out.intern(id))
                .collect();
            // Empty variants cannot be purchased but can be the first target of a rebind.
            out.paths[path].push(Variant {
                cost: cost as usize,
                grows,
            });
        }
        (out, paths)
    }
    fn intern(&mut self, name: &str) -> usize {
        if let Some(&id) = self.by_id.get(name) {
            return id;
        }
        let name: Arc<str> = name.into();
        let id = self.grows.len();
        self.by_id.insert(Arc::clone(&name), id);
        self.grows.push(Grow {
            name,
            modifier: Cell::Null,
            unknown_customization: false,
        });
        id
    }
    pub(super) fn get(&self, name: &str) -> &Cell {
        self.by_id
            .get(name)
            .map(|&i| &self.grows[i].modifier)
            .unwrap_or(&Cell::Null)
    }
    pub(super) fn profile(&self, paths: &[usize]) -> Profile {
        let max: usize = paths
            .iter()
            .map(|&i| {
                self.paths[i]
                    .iter()
                    .filter(|v| !v.grows.is_empty())
                    .map(|v| v.cost)
                    .max()
                    .unwrap_or(0)
            })
            .sum();
        let slots = (0..(max + 1) * (paths.len() + 1))
            .map(|_| OnceLock::new())
            .collect();
        let no_match = data!({"effects":[],"candidates":[],"modifiers":[],"unknown":[],"ambiguous":true,"pathCount":paths.len(),"options":[]});
        Profile {
            paths: paths.into(),
            slots,
            no_match,
        }
    }
    pub(super) fn customization<'a>(
        &self,
        p: &'a Profile,
        count: i32,
        path: Option<i32>,
    ) -> &'a Cell {
        if count < 0 || path.is_some_and(|i| i < 0 || i as usize >= p.paths.len()) {
            return &p.no_match;
        }
        let k = count as usize * (p.paths.len() + 1) + path.map_or(0, |i| i as usize + 1);
        let Some(slot) = p.slots.get(k) else {
            return &p.no_match;
        };
        slot.get_or_init(|| {
            // The reference deduplicates on ordered grow IDs *before* filtering on path.
            let mut options = Vec::new();
            let mut seen = HashSet::<Arc<[usize]>>::new();
            self.walk_options(
                &p.paths, 0, count as usize, &mut Vec::new(), &mut Vec::new(),
                &mut |selected, ids| {
                    if seen.contains(ids) { return; }
                    let ids: Arc<[usize]> = ids.into();
                    seen.insert(Arc::clone(&ids));
                    if path.is_none_or(|i| selected == [i as usize].as_slice()) {
                        options.push((selected.to_vec(), ids));
                    }
                },
            );
            let (mut candidates, mut modifiers, mut unknown) = (Vec::new(), Vec::new(), Vec::new());
            if let [(_, ids)] = options.as_slice() {
                for &id in ids.iter() {
                    let g = &self.grows[id];
                    candidates.push(data!({"customizationId":"","growEffectId":Cell::String(Arc::clone(&g.name)),"effectId":""}));
                    if !g.modifier.is_null() {
                        modifiers.push(&g.modifier);
                        if g.unknown_customization { unknown.push(&g.modifier); }
                    }
                }
            }
            let options: Vec<Cell> = options.into_iter().map(|(selected, ids)| {
                let names = Cell::array(ids.iter().map(|&i| Cell::String(Arc::clone(&self.grows[i].name))).collect());
                data!({"pathIndices":selected,"grows":names})
            }).collect();
            data!({"effects":[],"ambiguous":options.len()!=1 || modifiers.len()!=candidates.len(),"pathCount":p.paths.len(),"options":options,"modifiers":modifiers,"candidates":candidates,"unknown":unknown})
        })
    }
    fn walk_options(
        &self,
        paths: &[usize],
        i: usize,
        left: usize,
        selected: &mut Vec<usize>,
        ids: &mut Vec<usize>,
        visit: &mut impl FnMut(&[usize], &[usize]),
    ) {
        if i == paths.len() {
            if left == 0 {
                visit(selected, ids);
            }
            return;
        }
        self.walk_options(paths, i + 1, left, selected, ids, visit);
        for v in &self.paths[paths[i]] {
            if v.cost <= left && !v.grows.is_empty() {
                let start = ids.len();
                ids.extend_from_slice(&v.grows);
                selected.push(i);
                self.walk_options(paths, i + 1, left - v.cost, selected, ids, visit);
                selected.pop();
                ids.truncate(start);
            }
        }
    }
    pub(super) fn rebind<'a>(
        &'a self,
        sources: impl Iterator<Item = &'a Profile>,
        target: &Profile,
        count: i32,
        captured: &[&str],
    ) -> Result<Option<Vec<&'a str>>, ()> {
        if count < 0 {
            return Ok(None);
        }
        // Captured IDs form a small multiset, not an ordered key. Restore its counts
        // when unwinding rather than allocating a second array for each variant.
        let mut remaining = Vec::<(usize, usize)>::new();
        for &name in captured {
            let Some(&id) = self.by_id.get(name) else {
                return Ok(None);
            };
            if let Some((_, n)) = remaining.iter_mut().find(|(k, _)| *k == id) {
                *n += 1;
            } else {
                remaining.push((id, 1));
            }
        }
        let mut mapped = Vec::new();
        let mut result = None;
        for src in sources {
            self.walk_rebind(
                &src.paths,
                &target.paths,
                count as usize,
                &mut remaining,
                &mut mapped,
                &mut result,
            )?;
        }
        Ok(result.map(|ids| {
            ids.into_iter()
                .map(|i| self.grows[i].name.as_ref())
                .collect()
        }))
    }
    fn walk_rebind(
        &self,
        paths: &[usize],
        targets: &[usize],
        left: usize,
        remaining: &mut [(usize, usize)],
        mapped: &mut Vec<usize>,
        result: &mut Option<Vec<usize>>,
    ) -> Result<(), ()> {
        let Some((&path, rest)) = paths.split_first() else {
            if left == 0 && remaining.iter().all(|(_, n)| *n == 0) {
                match result {
                    Some(prior) if prior != mapped => return Err(()),
                    Some(_) => (),
                    None => *result = Some(mapped.clone()),
                }
            }
            return Ok(());
        };
        let (target, next) = targets
            .split_first()
            .map_or((0, &[][..]), |(&t, tail)| (t, tail));
        self.walk_rebind(rest, next, left, remaining, mapped, result)?;
        for v in &self.paths[path] {
            if v.cost > left || v.grows.is_empty() {
                continue;
            }
            let Some(replacement) = self.paths[target].iter().find(|t| t.cost == v.cost) else {
                continue;
            };
            let mut matched = 0;
            for &id in &v.grows {
                let Some((_, count)) = remaining.iter_mut().find(|(k, n)| *k == id && *n > 0)
                else {
                    break;
                };
                *count -= 1;
                matched += 1;
            }
            if matched == v.grows.len() {
                let len = mapped.len();
                mapped.extend_from_slice(&replacement.grows);
                self.walk_rebind(rest, next, left - v.cost, remaining, mapped, result)?;
                mapped.truncate(len);
            }
            for &id in &v.grows[..matched] {
                remaining.iter_mut().find(|(k, _)| *k == id).unwrap().1 += 1;
            }
        }
        Ok(())
    }
}
