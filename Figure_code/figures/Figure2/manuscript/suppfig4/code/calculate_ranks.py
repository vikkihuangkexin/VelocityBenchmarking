"""Calculate directional category ranks; no consistency or stability inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ['Real (Cell lineage/subtype)', 'Real (Cell cycle phase)',
          'Real (Time series)', 'Simulated (Dyngen)',
          'Simulated (Bursting)', 'Simulated (Lineage tracing)']
METRICS = ['AngleConsistency', 'CBDir', 'TransitionScore', 'GroundTruthCorrelation']
PAIR = ['TSvelo', 'RegVelo']


def read_measurements(root):
    metadata = pd.read_csv(root / 'inputs/real_metadata_TableS3_1211.csv')
    assert not metadata.dataset_number.duplicated().any()
    meta = metadata.set_index('dataset_number')
    labels = {'Cell lineage/subtype': GROUPS[0], 'Cell cycle phase': GROUPS[1],
              'Time phase': GROUPS[2], 'Time series': GROUPS[2]}
    records, mappings, manifest = [], {}, []
    for kind in ['real', 'simulation']:
        for metric in METRICS:
            if kind == 'real' and metric == 'GroundTruthCorrelation':
                continue
            path = root / 'inputs' / f'{metric}_scRNA_{kind}_02_summary.csv'
            table = pd.read_csv(path, dtype=str, keep_default_na=False)
            table = table.rename(columns={table.columns[0]: 'method'})
            table['method'] = table.method.str.strip().replace({'Tsvelo': 'TSvelo'})
            assert not table.method.duplicated().any(), path
            manifest.append({'file': str(path.relative_to(root)),
                             'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            for raw_id in table.columns[1:]:
                if kind == 'real':
                    if not raw_id.isdigit() or int(raw_id) not in meta.index:
                        raise ValueError(f'Unmapped real dataset: {raw_id}')
                    row = meta.loc[int(raw_id)]
                    label = str(row['Label type']).strip()
                    if label not in labels:
                        raise ValueError(f'Unresolved label for real dataset {raw_id}: {label}')
                    dataset_id, group = str(row.Data_ID).strip(), labels[label]
                    source = 'Supplementary_Tables_1211_usability_revise_HVG_updated.xlsx / Table S3 / No.'
                    detail = label
                else:
                    # Preserve exact headers: numbered and unnumbered names can be distinct datasets.
                    dataset_id = raw_id
                    if re.search('bursting', raw_id, re.I):
                        group = GROUPS[4]
                    elif re.search('lineage[-_]tracing', raw_id, re.I):
                        group = GROUPS[5]
                    elif re.search(r'(linear|cycle|bifurcating|trifurcating|disconnected)', raw_id, re.I):
                        group = GROUPS[3]
                    else:
                        raise ValueError(f'Unmapped simulation dataset: {raw_id}')
                    source, detail = 'Exact simulation header and recorded simulation families', group
                key = (kind, raw_id)
                mapping = dict(data_type=kind, dataset_raw=raw_id, dataset_id=dataset_id,
                               data_group=group, mapping_source=source, original_label=detail,
                               included=True, downsampling=False)
                if key in mappings:
                    assert mappings[key] == mapping
                mappings[key] = mapping
                for method, token in zip(table.method, table[raw_id]):
                    value = pd.to_numeric(pd.Series([token]), errors='coerce').iloc[0]
                    value = float(value) if pd.notna(value) and np.isfinite(value) else np.nan
                    records.append(dict(method=method, metric=metric, data_type=kind,
                                        dataset_id=dataset_id, data_group=group,
                                        raw_token=token, value=value, source_file=path.name))
    raw = pd.DataFrame(records)
    assert not raw.duplicated(['method', 'metric', 'data_type', 'dataset_id']).any()
    return raw, pd.DataFrame(mappings.values()), manifest


def task_z(frame):
    frame = frame.copy()
    keys = ['data_type', 'dataset_id', 'metric']
    g = frame.groupby(keys).value
    frame['task_n'] = g.transform('count')
    frame['task_mean'] = g.transform('mean')
    frame['task_sd'] = g.transform('std')
    frame['z'] = (frame.value - frame.task_mean) / frame.task_sd
    # Identical valid values have no directional preference: retain them as ties.
    tied = frame.value.notna() & frame.task_n.ge(2) & frame.task_sd.eq(0)
    frame.loc[tied, 'z'] = 0.0
    if (frame.value.notna() & frame.z.isna()).any():
        raise ValueError('A valid measurement has no comparable task-z; inspect task_n/task_sd.')
    return frame


def category_summary(tasks, methods, population):
    rows = []
    for group in GROUPS:
        part = tasks[tasks.data_group.eq(group)]
        for method in methods:
            p = part[part.method.eq(method)]
            valid = p[p.value.notna()]
            components = p.groupby('metric').z.mean().dropna()
            score = components.mean() if len(components) else np.nan
            rows.append(dict(population=population, method=method, data_group=group,
                             accuracy_score=score, n_components=len(components),
                             n_valid_measurements=len(valid), n_datasets=valid.dataset_id.nunique(),
                             n_zero_measurements=int(valid.value.eq(0).sum()),
                             n_negative_measurements=int(valid.value.lt(0).sum()),
                             gray_reason='' if len(valid) else
                             ('simulation_excluded' if population == 'paired_real' and
                              group.startswith('Simulated') else 'no_valid_directional_measurement')))
    summary = pd.DataFrame(rows)
    summary['accuracy_rank'] = summary.groupby('data_group').accuracy_score.rank(
        ascending=False, method='average')
    assert summary.accuracy_rank.isna().equals(summary.n_valid_measurements.eq(0))
    return summary


def calculate(root):
    out = root / 'tables'
    out.mkdir(exist_ok=True)
    methods = pd.read_csv(root / 'inputs/methods_26.csv').method.tolist()
    raw, mapping, manifest = read_measurements(root)
    main = task_z(raw[raw.method.isin(methods)])
    # Intersection across both tools and all THREE directional metrics, before grouping.
    pair_raw = raw[raw.method.isin(PAIR) & raw.data_type.eq('real')].copy()
    cover = pair_raw[pair_raw.value.notna()].groupby('dataset_id').size()
    common = cover[cover.eq(2 * 3)].index
    pair = task_z(pair_raw[pair_raw.dataset_id.isin(common)])
    pair_raw['shared_all_three_metrics'] = pair_raw.dataset_id.isin(common)
    pair_raw.to_csv(out / 'pair_overlap_audit.csv', index=False)
    main_summary = category_summary(main, methods, 'main26')
    pair_summary = category_summary(pair, PAIR, 'paired_real')
    # Display order uses the finalized Combined scheme: equal real/simulation
    # weight within shared metrics, then equal available directional components.
    comp = main.groupby(['method', 'metric', 'data_type']).z.mean().unstack('data_type')
    comp['combined_component'] = np.where(
        comp.index.get_level_values('metric') == 'GroundTruthCorrelation',
        comp['simulation'], (comp['real'] + comp['simulation']) / 2)
    order = comp.combined_component.groupby('method').mean().reindex(methods).rename('accuracy_score').reset_index()
    order['accuracy_rank'] = order.accuracy_score.rank(ascending=False, method='average')
    order['fixed_order'] = order.method.map({m: i for i, m in enumerate(methods)})
    order = order.sort_values(['accuracy_rank', 'fixed_order'], na_position='last')
    for pop, summary, ms in [('main26', main_summary, order.method.tolist()),
                             ('paired_real', pair_summary, PAIR)]:
        matrix = summary.pivot(index='method', columns='data_group', values='accuracy_rank').reindex(index=ms, columns=GROUPS)
        matrix.to_csv(out / f'{pop}_rank_matrix.csv', float_format='%.17g')
        summary.to_csv(out / f'{pop}_scores_and_coverage.csv', index=False, float_format='%.17g')
    order.to_csv(out / 'main26_column_order.csv', index=False, float_format='%.17g')
    mapping.to_csv(root / 'dataset_group_mapping.csv', index=False)
    pd.concat([main.assign(population='main26'), pair.assign(population='paired_real')]).to_csv(out / 'directional_task_z.csv', index=False, float_format='%.17g')
    comp.to_csv(out / 'main26_display_order_components.csv', float_format='%.17g')
    excluded = raw[~raw.method.isin(methods + PAIR)].method.unique().tolist()
    checks = dict(status='PASS', main_methods=len(methods), paired_methods=PAIR,
                  shared_real_datasets=len(common),
                  shared_real_by_category=mapping[(mapping.data_type.eq('real')) &
                      mapping.dataset_id.isin(common)].data_group.value_counts().to_dict(),
                  main_raw_valid_values=int(main.value.notna().sum()),
                  retained_main_zero_values=int(main.value.eq(0).sum()),
                  retained_main_negative_values=int(main.value.lt(0).sum()),
                  category_dataset_counts=mapping.data_group.value_counts().to_dict(),
                  excluded_other_methods=excluded,
                  simulation_pair_rows=int(raw[raw.data_type.eq('simulation') & raw.method.isin(PAIR)].shape[0]),
                  only_directional_metrics=sorted(main.metric.unique().tolist()),
                  all_valid_cells_have_rank=True,
                  aggregation='sample task-z across population; mean within metric/category; equal available metric components',
                  global_order_only='Combined order affects columns, never category ranks',
                  mapping_source='Table S3, 1211 HVG-updated workbook',
                  input_files=manifest)
    assert checks['main_methods'] == 26 and checks['simulation_pair_rows'] == 0
    (out / 'validation.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in checks.items() if k != 'input_files'}, ensure_ascii=False, indent=2))
    return checks


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    calculate(p.parse_args().root.resolve())
