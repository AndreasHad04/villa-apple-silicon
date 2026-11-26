#!/usr/bin/env python3
"""Generate the M7SNAP README section (snapping segments onto the m7 surface prediction, with its PHerc. 343 ink
control and the blinded review on the eligible scrolls) from measured JSON.

Working tree: `python ops/make_m7snap_section.py --summary` rebuilds results/flscreen/m7snap_summary.json from the raw
results, `--write` splices the section into public/README.md between the M7SNAP markers. Published repo:
section_text(summary) regenerates the section from the shipped summary alone, which bench/verify_claims.py checks.
"""
import argparse
import json
from pathlib import Path

BEGIN, END = '<!-- M7SNAP:BEGIN -->', '<!-- M7SNAP:END -->'
SHIFTS = [('n343_p6', '+6'), ('n343_p9', '+9'), ('n343_p12', '+12'), ('n343_m12', '-12')]
MESHES = [('0800', 'PHerc0800 pscamillo z14672_w040'), ('0813', 'PHerc0813 pscamillo z13088_w100'),
          ('0257', 'PHerc0257 ketchupbyheinz 5170_5554_5660')]


def build_summary(root: Path) -> dict:
    j = lambda p: json.loads((root / p).read_text())
    dt = j('results/depthtol/depthtol.json')['summary']
    al = j('results/flscreen/m7align.json')
    geo = j('results/flscreen/m7ink/geometry.json')['copies']
    ink = j('results/flscreen/m7ink/m7ink.json')['copies']
    modes = j('results/flscreen/snap_modes.json')
    g = j('results/flscreen/m7geom.json')
    rv = j('results/flscreen/review2/score.json')
    key = j('results/flscreen/review2/.key/key.json')
    shifts = []
    for tag, lab in SHIFTS:
        shifts.append(dict(tag=tag, shift=lab, moved_auc=ink[tag]['letters']['auc'], snapped_auc=ink[tag + '_m7t']['letters']['auc'],
                           original_auc=ink[tag + '_m7t']['original_same_px']['auc'],
                           dist_median=geo[tag + '_m7t']['letter_dist_median'], within_1_5=geo[tag + '_m7t']['letter_share_within_1_5'],
                           valid_share=ink[tag + '_m7t']['valid_share']))
    band_ink = {t: dict(auc=ink[f'n343_{t}_m7b']['letters']['auc'], original_auc=ink[f'n343_{t}_m7b']['original_same_px']['auc'],
                        valid_share=ink[f'n343_{t}_m7b']['valid_share']) for t in ('p9', 'm12')}
    mtab = [dict(tag=t, label=lab, **{m: modes[m][t] for m in ('track', 'overlap', 'band')}) for t, lab in MESHES]
    rough = {m: [modes[m][t]['roughness'] for t, _ in MESHES] for m in ('track', 'band')}
    pairs = [t for t in key if 'pair' in t]
    return dict(
        depth=dict(minus=dt['half_width']['minus'], plus=dt['half_width']['plus']),
        align=al, shifts=shifts, band_ink=band_ink, modes=mtab,
        roughness={m: [min(v), max(v)] for m, v in rough.items()},
        eligible=dict(snapped=g['snapped'], kept_median=g['kept_median'], kept_median_track=g['kept_median_track'],
                      sample=g['sample'], ratio_median=g['ratio_median']),
        review=dict(pairs=rv['pairs'], m7_higher=rv['m7_higher'], orig_higher=rv['orig_higher'], tied=rv['tied'],
                    sign_p=rv['sign_p'], meshes=len({(t['scroll'], t['mesh'].removesuffix('_m7')) for t in pairs}),
                    scrolls=len({t['scroll'] for t in pairs}), ref_letters=sum(t['kind'] == 'ref_letter' for t in key),
                    ref_blanks=sum(t['kind'] == 'ref_blank' for t in key),
                    refs=[dict(rater=h, letters=v['mean_letters'], blanks=v['mean_blanks']) for h, v in sorted(rv['references'].items())]))


def section_text(s: dict) -> str:
    a, n = s['align']['sources'], s['align']['nieuwlaar']
    L = [BEGIN, '', '## Putting segments on the inked surface: the m7 snap, checked on the PHerc. 343 letters (2026-11-26)', '',
         f"reader-v3 sees letters only near the right depth. On the PHerc. 343 letters its contrast halves {s['depth']['minus']} "
         f"layers below and {s['depth']['plus']} layers above the best reading window (letter mesh read at 11 depth offsets from -12 to +12). The "
         "organisers' m7 surface prediction marks the surface those letters sit on: the letter mesh has an m7 run within 1 "
         f"layer at {n['letter_within1']:.1%} of its letter-box vertices, and m7 reads {n['letter_m7_at_mesh']} of 255 there. "
         'The public segments of the First Letters scrolls do not sit on it. Within 1 layer of an m7 run, median per source:', '',
         '| segments | sampled | scrolls | vertices within 1 layer of m7 | m7 at the segment (0-255) |', '|---|---|---|---|---|']
    for k, lab in (('psc', 'pscamillo meshes'), ('ks', 'ketchupbyheinz patches'), ('vt', 'our VC3D traces')):
        L.append(f"| {lab} | {a[k]['units']} | {a[k]['scrolls']} | {a[k]['within1_median']:.1%} | {a[k]['m7_at_mesh_median']} |")
    L.append(f"| PHerc. 343 letter mesh | 1 | 1 | {n['within1']:.1%} ({n['letter_within1']:.1%} in the letter boxes) | "
             f"{n['m7_at_mesh']} ({n['letter_m7_at_mesh']} in the letter boxes) |")
    L += ['', '`firstletters/snap_m7.py` (one file next to `render_tifxyz.py`) moves a tifxyz segment onto the m7 surface of its '
          'scan. Per vertex it reads m7 at 15 layers on either side along the renderer\'s normal, follows one m7 band from '
          'vertex to vertex (a neighbour joins when its band shares a layer with the band it is reached from), smooths the '
          'offsets without leaving the band, and cuts the segment where neighbouring vertices sit on different sheets, so no '
          'rendered quad spans two sheets.', '',
          '**Ink control on PHerc. 343.** The letter mesh moved along its own normals so the letters leave reader-v3\'s depth '
          'window, then snapped. Letter-box AUC (box pixels against a ring around them), same reading recipe throughout:', '',
          '| moved by (layers) | moved copy | snapped copy | original on the same pixels | snapped letter vertices: median distance to the original (voxels) |',
          '|---|---|---|---|---|']
    for r in s['shifts']:
        L.append(f"| {r['shift']} | {r['moved_auc']:.4f} | {r['snapped_auc']:.4f} | {r['original_auc']:.4f} | {r['dist_median']} |")
    p12 = [r for r in s['shifts'] if r['tag'] == 'n343_p12'][0]
    L += ['', f"Moved +12 the copy lands on the next sheet up ({p12['dist_median']} voxels from the letters) and reads nothing "
          'there: the snap brings a segment back when it is within about half a sheet spacing of its sheet, and otherwise '
          'puts it on the neighbouring sheet, which is still a sheet surface.', '',
          '**Area kept.** Following run centres cuts a segment wherever neighbouring centres differ by more than 3 layers, '
          'which happens inside one band because run centres jitter. Following shared band layers keeps much more:', '',
          '| segment | share of vertices kept, centres | kept, shared layers | inside the vertex\'s own band, shared layers |',
          '|---|---|---|---|']
    for m in s['modes']:
        L.append(f"| {m['label']} | {m['track']['kept']:.3f} | {m['band']['kept']:.3f} | {m['band']['in_band']:.3f} |")
    bi = s['band_ink']
    L += ['', f"On PHerc. 343 the band-following copies read the letters as well (AUC {bi['p9']['auc']:.4f} and "
          f"{bi['m12']['auc']:.4f} against {bi['p9']['original_auc']:.4f} and {bi['m12']['original_auc']:.4f} for the original "
          f"on the same pixels) with {bi['p9']['valid_share']:.3f} and {bi['m12']['valid_share']:.3f} of the canvas valid, "
          'against ' + ' and '.join(f"{r['valid_share']:.3f}" for r in s['shifts'] if r['tag'] in ('n343_p9', 'n343_m12'))
          + ' when following centres. Their surfaces are bumpier: on the three segments above the offset changes by '
          f"{s['roughness']['band'][0]} to {s['roughness']['band'][1]} layers between neighbouring vertices, against "
          f"{s['roughness']['track'][0]} to {s['roughness']['track'][1]} when following centres, well inside "
          'reader-v3\'s depth tolerance.', '']
    e, v = s['eligible'], s['review']
    L += [f"**On the eligible scrolls.** {e['snapped']} public segments snapped (by nearest run, then following centres): "
          f"the median keeps {e['kept_median']:.1%} of its vertices ({e['kept_median_track']:.1%} following centres), and m7 at the snapped surface is {e['ratio_median']} times its median "
          f"along the profile ({e['sample']} segments sampled). A blinded paired review then compared snapped and original "
          f"maps of the same square: {v['pairs']} pairs from {v['meshes']} segments on {v['scrolls']} scrolls, two raters, "
          f"sealed key, {v['ref_letters']} letter and {v['ref_blanks']} blank reference tiles mixed in. The snapped map was "
          f"rated higher in {v['m7_higher']} pairs, the original in {v['orig_higher']}, {v['tied']} tied (sign test p "
          f"{v['sign_p']:.2f}). Both raters rated the letter references above the blanks (" +
          ', '.join(f"rater {r['rater']} {r['letters']} against {r['blanks']}" for r in v['refs']) +
          '). So on these segments the reading window already sat close enough, and snapping showed no hidden letters. '
          'It matters where a segment sits more than about 5 layers from the nearest sheet surface, where reader-v3\'s '
          f"contrast is already falling (AUC {[r for r in s['shifts'] if r['tag'] == 'n343_p6'][0]['moved_auc']:.2f} moved +6 "
          'above).', '',
          '**Limits.** m7 bands are about 4 layers thick and touching sheets merge into one band. The capture radius is half '
          'the sheet spacing. No letters were found on the eligible scrolls with it so far.', '',
          '```', 'python firstletters/snap_m7.py SEGMENT_DIR VOLUME_URL OUT_DIR           # band mode, the default',
          'python firstletters/snap_m7.py SEGMENT_DIR VOLUME_URL OUT_DIR --mode track', '```', '', END]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    sj = root / 'results/flscreen/m7snap_summary.json'
    if a.summary:
        sj.write_text(json.dumps(build_summary(root), indent=1))
    s = json.loads(sj.read_text())
    text = section_text(s)
    if a.write:
        rd = root / 'public/README.md'
        t = rd.read_text()
        if BEGIN in t:
            t = t[:t.index(BEGIN)] + text + t[t.index(END) + len(END) + 1:]
        else:
            t = t.rstrip('\n') + '\n\n' + text
        rd.write_text(t)
    print(text)


if __name__ == '__main__':
    main()
