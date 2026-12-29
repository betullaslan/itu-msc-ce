"""Create publication tables and figures from saved final runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from campus_wifi.instances import load_instance
from run_final_experiments import ROOT, csv_write, is_sensitivity

COLORS = {"exact":"#24558a","greedy":"#b77a32","heuristic":"#17806c"}
LABELS = {"exact":"CBC","greedy":"Greedy","heuristic":"FA-GLS"}


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def number(row,key):
    return float(row[key]) if row.get(key) not in (None,"") else float("nan")


def table(output,name,rows,columns):
    selected=[{key:r.get(key) for key in columns} for r in rows]
    csv_write(output/"tables"/f"{name}.csv",selected)


def save(fig,folder,name):
    fig.savefig(folder/f"{name}.png",dpi=300,bbox_inches="tight")
    plt.close(fig)


def placement(output,folder,ident,name):
    instance=load_instance(ROOT/"data"/f"{ident}.json")
    fig,axes=plt.subplots(1,2,figsize=(14,4.5),sharex=True,sharey=True,layout="constrained")
    for ax,method in zip(axes,("exact","heuristic")):
        path=output/method/f"{ident}_1.json"
        if not path.exists():
            plt.close(fig)
            return
        result=json.loads(path.read_text())
        selected=set(result["selected_ap_ids"])
        covered=set(result["covered_demand_ids"])
        for zone in instance["zones"]:
            x,y,x1,y1=zone["bounds"]
            ax.add_patch(Rectangle((x,y),x1-x,y1-y,fill=False,edgecolor="#777777",linestyle="--"))
            ax.text((x+x1)/2,y1+4,zone["name"].replace("_"," "),ha="center",fontsize=8)
        for ap in instance["candidate_aps"]:
            if ap["id"] in selected:
                ax.add_patch(Circle((ap["x"],ap["y"]),instance["radius"],color=COLORS[method],alpha=.12))
        for flag,color,label in [(True,"#17806c","Covered"),(False,"#b94a48","Uncovered")]:
            points=[p for p in instance["demand_points"] if (p["id"] in covered)==flag]
            ax.scatter([p["x"] for p in points],[p["y"] for p in points],
                       s=[12+2*p["users"] for p in points],c=color,label=label,alpha=.8)
        for flag,marker,color,label in [(False,"+","#777777","Candidate AP"),(True,"^",COLORS[method],"Selected AP")]:
            aps=[a for a in instance["candidate_aps"] if (a["id"] in selected)==flag]
            ax.scatter([a["x"] for a in aps],[a["y"] for a in aps],marker=marker,c=color,label=label)
        ax.set_title(f"{LABELS[method]} | {result['status']} | {result['covered_users']} users")
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.set_ylabel("Northing (m)")
    for ax in axes:
        ax.set_xlabel("Easting (m)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, fontsize=8)
    save(fig,folder,name)


def generate_sensitivity_table(output, rows=None):
    output = Path(output)
    if rows is None:
        rows = read_csv(output/"comparison_summary.csv")
    table(output, "06_sensitivity", [r for r in rows if is_sensitivity(r["instance_id"])],
          ["instance_id", "exact_objective", "greedy_objective", "heuristic_objective",
           "heuristic_feasible", "heuristic_optimality_gap_percent"])


def generate(output):
    output=Path(output)
    rows=read_csv(output/"comparison_summary.csv")
    zones=read_csv(output/"zone_coverage.csv")
    stages=read_csv(output/"algorithm_stage_summary.csv")
    dataset=json.loads((output/"dataset_characteristics.json").read_text())
    folder=output/"figures"
    folder.mkdir(parents=True,exist_ok=True)
    table(output,"01_datasets",dataset,["instance_id","demand_count","candidate_count","total_users","ap_budget","coverage_radius","cross_zone_candidates"])
    table(output,"02_exact_vs_heuristic",rows,["instance_id","exact_objective","exact_status","exact_runtime_seconds","heuristic_objective","heuristic_feasible","heuristic_runtime_seconds","heuristic_optimality_gap_percent"])
    joined=[dict(r,**{k:v for k,v in next((s for s in stages if s["instance_id"]==r["instance_id"]),{}).items() if k not in r}) for r in rows]
    for r in joined:
        r["runtime_difference"]=number(r,"heuristic_runtime_seconds")-number(r,"greedy_runtime_seconds")
    table(output,"03_greedy_vs_fagls",joined,["instance_id","greedy_objective","greedy_feasible","objective_after_repair","heuristic_objective","heuristic_feasible","local_search_improvement","runtime_difference"])
    for zone in zones:
        zone["required_coverage_percent"] = 100 * number(zone, "required_ratio")
    table(output,"04_zone_coverage",[z for z in zones if z["instance_id"] in ("main_30","cross_zone_150")],["instance_id","algorithm","zone_name","required_coverage_percent","covered_users","coverage_percent"])
    table(output,"05_scalability",[r for r in rows if int(r["demand_count"])>=300],["instance_id","demand_count","candidate_count","exact_status","exact_objective","exact_best_bound","exact_runtime_seconds","heuristic_objective","heuristic_runtime_seconds","heuristic_bound_gap_percent","heuristic_optimality_gap_percent"])
    generate_sensitivity_table(output, rows)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    placement(output,folder,"main_30","01_main_placement")
    placement(output,folder,"cross_zone_150","02_cross_zone_placement")
    x=list(range(len(rows)))
    labels=[r["instance_id"].replace("cross_zone_","CZ ").replace("main_30_","M30 ").replace("_seed_"," / ").replace("_"," ") for r in rows]
    for metric,name,ylabel,log in [("coverage_percent","03_coverage","Covered users (%)",False),("runtime_seconds","04_runtime","Median runtime (s, log scale)",True)]:
        fig,ax=plt.subplots(figsize=(max(9,len(rows)*.4),5),layout="constrained")
        for i,method in enumerate(COLORS):
            ax.bar([v+(i-1)*.25 for v in x],[number(r,f"{method}_{metric}") for r in rows],width=.24,color=COLORS[method],label=LABELS[method])
        ax.set_xticks(x,labels,rotation=65,ha="right")
        ax.set_ylabel(ylabel)
        if log:
            ax.set_yscale("log")
        ax.legend()
        save(fig,folder,name)
    eligible=[r for r in rows if r.get("heuristic_optimality_gap_percent")]
    fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
    ax.bar(range(len(eligible)),[number(r,"heuristic_optimality_gap_percent") for r in eligible],color=COLORS["heuristic"])
    ax.set_xticks(range(len(eligible)),[r["instance_id"] for r in eligible],rotation=65,ha="right")
    ax.set_ylabel("Deviation from proven optimum (%)")
    save(fig,folder,"05_optimality_gap")
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    for method in COLORS:
        for status,marker in ([("optimal","o"),("time","x")] if method=="exact" else [("all","o")]):
            selected=[r for r in rows if (status=="all" or (status=="optimal" and r.get("exact_status")=="optimal") or (status=="time" and r.get("exact_status","").startswith("time_limit")))]
            ax.scatter([int(r["demand_count"]) for r in selected],[number(r,f"{method}_runtime_seconds") for r in selected],color=COLORS[method],marker=marker,label=LABELS[method]+" "+status)
    ax.set_yscale("log")
    ax.set_xlabel("Demand points")
    ax.set_ylabel("Median runtime (s, log scale)")
    ax.legend()
    save(fig,folder,"06_scalability")
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True,layout="constrained")
    for ax,ident in zip(axes,("cross_zone_150","cross_zone_150_no_zone_minimums")):
        vals=[]
        for i,method in enumerate(COLORS):
            vals=[z for z in zones if z["instance_id"]==ident and z["algorithm"]==method]
            ax.bar([j+(i-1)*.25 for j in range(len(vals))],[number(z,"coverage_percent") for z in vals],width=.24,color=COLORS[method],label=LABELS[method])
        for j,z in enumerate(vals):
            ax.hlines(100*number(z,"required_ratio"),j-.4,j+.4,color="black",linewidth=2)
        ax.set_xticks(range(len(vals)),[z["zone_name"].replace("_"," ") for z in vals],rotation=20)
        ax.set_title("Fairness required" if ident=="cross_zone_150" else "No zone minimums")
    axes[0].set_ylabel("Zone coverage (%)")
    axes[0].plot([],[],color="black",label="Required minimum")
    axes[0].legend()
    save(fig,folder,"07_zone_fairness")
    fig,ax=plt.subplots(figsize=(10,4),layout="constrained")
    ax.bar(range(len(stages)),[number(s,"local_search_improvement") for s in stages],color=COLORS["heuristic"])
    for i,s in enumerate(stages):
        if s["greedy_initial_feasible"]=="False":
            ax.annotate("Repair" if s["feasible_after_repair"]=="True" else "Infeasible",(i,0),rotation=90,fontsize=7)
    ax.set_xticks(range(len(stages)),[s["instance_id"] for s in stages],rotation=65,ha="right")
    ax.set_ylabel("Feasible local-search gain (users)")
    save(fig,folder,"08_local_search")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=ROOT / "results" / "final")
    parser.add_argument("--sensitivity-only", action="store_true")
    args = parser.parse_args()
    if args.sensitivity_only:
        generate_sensitivity_table(args.output_dir)
    else:
        generate(args.output_dir)
