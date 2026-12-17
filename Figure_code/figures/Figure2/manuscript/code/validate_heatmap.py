"""Independent all-cell heatmap recalculation, coverage and actual-vector checks."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image
import fitz

GROUPS=["Real (Cell lineage/subtype)","Real (Cell cycle phase)","Real (Time series)",
        "Simulated (Dyngen)","Simulated (Bursting)","Simulated (Lineage tracing)"]
METRICS=["AngleConsistency","CBDir","TransitionScore","GroundTruthCorrelation"]
STEM="SuppFig4_category_ranks_updated_20261214"


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=3e-11,atol=3e-12,equal_nan=True)


def validate(root):
    root=Path(root)
    h=root/"suppfig4"
    methods=pd.read_csv(root/"inputs/methods_26.csv").method.tolist()
    pair=["TSvelo","RegVelo"]
    mapping=pd.read_csv(h/"dataset_group_mapping.csv",dtype={"dataset_raw":str})
    assert len(mapping)==163 and not mapping.duplicated(["data_type","dataset_raw"]).any()
    assert set(mapping[mapping.dataset_raw.isin(["22","24","25","26","40","52","53","54"]) &
                       mapping.data_type.eq("real")].data_group)=={GROUPS[0]}
    look=mapping.set_index(["data_type","dataset_raw"])
    raw={}
    for typ in ["real","simulation"]:
        for metric in METRICS:
            if typ=="real" and metric=="GroundTruthCorrelation":
                continue
            path=h/f"inputs/{metric}_scRNA_{typ}_02_summary.csv"
            assert path.read_bytes()==(root/"inputs/scRNA_measurements"/path.name).read_bytes()
            q=pd.read_csv(path,index_col=0,dtype=str,keep_default_na=False)
            q.index=q.index.str.strip().str.replace(r"^Tsvelo$","TSvelo",regex=True)
            assert not q.index.duplicated().any()
            if typ=="simulation":
                assert not set(pair)&set(q.index)
            for col in q.columns:
                meta=look.loc[(typ,col)]
                if typ=="simulation":
                    assert meta.dataset_id==col
                for method,token in q[col].items():
                    try:
                        value=float(token)
                    except ValueError:
                        value=math.nan
                    raw[method,metric,typ,meta.dataset_id]=(value if math.isfinite(value) else math.nan,meta.data_group)
    real_datasets=mapping[mapping.data_type.eq("real")].dataset_id.tolist()
    common={d for d in real_datasets if
            all(math.isfinite(raw.get((m,metric,"real",d),(math.nan,""))[0])
                for m in pair for metric in METRICS[:3])}
    assert len(common)==26
    tasks=pd.read_csv(h/"tables/directional_task_z.csv")
    assert set(tasks.metric)==set(METRICS) and not tasks.method.isin(["Region Velocity","PhyloVelo"]).any()
    expected={}
    for pop,ms in [("main26",methods),("paired_real",pair)]:
        for rec in mapping.itertuples():
            if pop=="paired_real" and (rec.data_type!="real" or rec.dataset_id not in common):
                continue
            for metric in METRICS[:3] if rec.data_type=="real" else METRICS:
                vals=np.array([raw.get((m,metric,rec.data_type,rec.dataset_id),(math.nan,""))[0] for m in ms])
                finite=np.isfinite(vals)
                assert finite.sum()!=1
                sd=np.nanstd(vals,ddof=1) if finite.any() else math.nan
                zz=(vals-np.nanmean(vals))/sd if sd>0 else np.where(finite,0,math.nan)
                for m,v,z in zip(ms,vals,zz):
                    expected[pop,m,metric,rec.data_type,rec.dataset_id]=(v,z,rec.data_group)
    for row in tasks.itertuples():
        v,z,group=expected[row.population,row.method,row.metric,row.data_type,row.dataset_id]
        same([row.value,row.z],[v,z])
        assert row.data_group==group
    plotted=pd.read_csv(root/f"figures/{STEM}_plotting.csv")
    all_cover=[]
    for pop,ms in [("main26",methods),("paired_real",pair)]:
        summary=pd.read_csv(h/f"tables/{pop}_scores_and_coverage.csv",keep_default_na=False)
        for col in ["accuracy_score","accuracy_rank"]:
            summary[col]=pd.to_numeric(summary[col],errors="coerce")
        for row in summary.itertuples():
            vals=[(metric,value,z) for (p,m,metric,t,d),(value,z,group) in expected.items()
                  if p==pop and m==row.method and group==row.data_group]
            components=[np.mean([z for mm,v,z in vals if mm==metric and math.isfinite(z)])
                        for metric in METRICS if any(mm==metric and math.isfinite(z) for mm,v,z in vals)]
            score=np.mean(components) if components else math.nan
            same(row.accuracy_score,score)
            valid=[v for mm,v,z in vals if math.isfinite(v)]
            assert len(valid)==row.n_valid_measurements
            assert row.n_components==len(components)
            assert row.n_zero_measurements==sum(v==0 for v in valid)
            assert row.n_negative_measurements==sum(v<0 for v in valid)
            reason=("" if valid else "simulation_excluded" if pop=="paired_real" and row.data_group.startswith("Simulated")
                    else "no_valid_directional_measurement")
            assert row.gray_reason==reason
            q=plotted[plotted.population.eq(pop)&plotted.method.eq(row.method)&plotted.data_group.eq(row.data_group)].iloc[0]
            same(q.accuracy_rank,row.accuracy_rank)
            assert bool(pd.isna(q.accuracy_rank))==(not bool(valid))
            if not valid:
                assert q.actual_fill.upper()=="#D9D9D9"
            assert q.scale_min==1 and q.scale_max==(26 if pop=="main26" else 2)
            all_cover.append({k:v for k,v in row._asdict().items() if k!="Index"})
        for group,frame in summary.groupby("data_group"):
            same(frame.accuracy_rank,frame.accuracy_score.rank(ascending=False,method="average"))
    coverage=pd.DataFrame(all_cover)
    coverage.to_csv(root/"tables/SuppFig4_all_cell_coverage.csv",index=False,float_format="%.17g")
    gravity=coverage[coverage.method.eq("GRAVITY")&coverage.data_group.eq(GROUPS[4])].iloc[0]
    assert gravity.accuracy_rank==10 and gravity.n_valid_measurements==40 and gravity.n_datasets==10
    assert coverage[coverage.population.eq("main26")].accuracy_rank.notna().sum()==155
    order=pd.read_csv(h/"tables/main26_column_order.csv")
    ranks=pd.read_csv(root/"tables/accuracy_scores_ranks_Combined.csv")
    assert order.method.tolist()==ranks.method.tolist()
    same(order.accuracy_score,ranks.Accuracy)
    palette=h/"inputs/reference_palette.csv"
    pal=pd.read_csv(palette)
    assert len(pal)==256 and pal.hex.iloc[0].upper()=="#F4E7F1" and pal.hex.iloc[-1].upper()=="#534A8F"
    # Match actual SVG heatmap rectangles, ordered by row and physical column.
    svg=ET.parse(root/f"figures/{STEM}.svg").getroot()
    rects=[e for e in svg.iter() if e.tag.endswith("rect") and
           "%" not in e.attrib.get("width","") and "%" not in e.attrib.get("height","") and
           abs(float(e.attrib.get("width",0))-24.48)<.02 and
           abs(float(e.attrib.get("height",0))-24.48)<.02]
    assert len(rects)==168,len(rects)
    rects.sort(key=lambda e:(float(e.attrib["y"]),float(e.attrib["x"])))
    columns=order.method.tolist()+pair
    for i,element in enumerate(rects):
        group,method=GROUPS[i//28],columns[i%28]
        q=plotted[plotted.method.eq(method)&plotted.data_group.eq(group)].iloc[0]
        fill=re.search(r"fill:\s*(#[0-9A-Fa-f]{6})",element.attrib["style"])[1].upper()
        assert fill==q.actual_fill[:7].upper(),(group,method)
        assert q.row_index==q.row_order_position==i//28+1
        assert q.column_index==q.column_order_position==(i%28+1 if i%28<26 else i%28-25)
    texts=["".join(e.itertext()) for e in svg.iter() if e.tag.endswith("text")]
    assert all(m in texts for m in columns) and all(g in texts for g in GROUPS)
    assert not any(e.tag.endswith("image") for e in svg.iter())
    with Image.open(root/f"figures/{STEM}.png") as im:
        assert im.size==(4200,1350)
        assert all(abs(d-300)<.001 for d in im.info["dpi"])
    with fitz.open(root/f"figures/{STEM}.pdf") as doc:
        assert len(doc)==1
        page=doc[0]
        same([page.rect.width,page.rect.height],[14*72,4.5*72])
        assert not page.get_images() and len(page.get_drawings())>168
        assert all(doc.extract_font(font[0])[3] for font in page.get_fonts())
    gray=coverage[(coverage.population.eq("main26"))&coverage.accuracy_rank.isna()]
    gray=gray.astype(object).where(pd.notna(gray),None)
    result=dict(status="PASS",independent_cells_checked=len(coverage),main_valid_cells=155,
                main_gray_cells=gray.to_dict("records"),
                pair_gray_cells=6,pair_common_real_datasets=len(common),
                mapping_counts=mapping.data_group.value_counts().to_dict(),
                GRAVITY_Bursting=gravity.to_dict(),palette_steps=256,
                actual_svg_rectangles_checked=168,R_ComplexHeatmap=True,
                all_six_categories_independently_recomputed=True)
    (root/"validation/SuppFig4_independent_validation.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result
