"""Build reviewable budget proposals from measured costs and real video durations."""

import hashlib
import json
import math
from pathlib import Path
from video_event_highlights.data.protocol import write_json


def main():
    root=Path(__file__).resolve().parents[1]
    report=json.loads((root/'docs/checks/resources.windows.json').read_text())
    videos=json.loads((root/'experiments/manifests/soccernet-v1/videos.json').read_text())
    def window_count(row):
        remaining=row['duration_ms']-8000
        return 1 if remaining<=0 else remaining//1000+1+int(remaining%1000!=0)
    def choose(split,count):
        matches={row['match_id'] for row in videos if row['split']==split}
        selected=sorted(matches,key=lambda name:hashlib.sha256(('42:'+split+':'+name).encode()).hexdigest())[:count]
        return selected,sum(window_count(row) for row in videos if row['split']==split and row['match_id'] in selected)
    total_cost=sum(row['per_window_pipeline_mean_seconds'] for row in report['extractors'].values())
    total_bytes=sum(row['shard_bytes_mean'] for row in report['extractors'].values())*1.3
    budgets={}
    for name,train,matches,cap in [('quick',4096,2,48),('balanced',10000,5,96)]:
        valid,vcount=choose('valid',matches); test,tcount=choose('test',matches)
        total=train+vcount+tcount
        extraction_hours=total*total_cost/3600
        steps=math.ceil(train/16)*100
        head_hours=sum(h['training_step_seconds']['median']*steps for h in report['heads'].values())/3600
        # Conservative repeated file-read cost: two ResNet heads + one head per video family.
        read_cost=(2*report['extractors']['resnet18']['read_seconds']['mean']+
                   report['extractors']['x3d_s']['read_seconds']['mean']+report['extractors']['slowfast_r50']['read_seconds']['mean'])
        head_hours+=read_cost*train*100/3600
        base=extraction_hours+head_hours
        budgets[name]={'status':'proposal_not_authorised','train_windows':train,'valid_matches':valid,'test_matches':test,
                       'valid_windows':vcount,'test_windows':tcount,'total_windows_per_extractor':total,
                       'seed':[42],'max_epochs':100,'patience':15,'head_batch_size':16,'extraction_batch_size':1,
                       'linear_extraction_hours':extraction_hours,'estimated_head_training_with_reads_hours':head_hours,
                       'planning_range_machine_hours':[base*2,base*3],'hard_cap_machine_hours':cap,
                       'estimated_cache_gib_with_30percent_overhead':total*total_bytes/2**30,
                       'cache_cap_gib':20 if name=='quick' else 30,
                       'stop_rules':['stop at time/disk cap and report, no silent subsampling',
                                     'stop on OOM or nonfinite loss; no model substitution',
                                     'validation only for tuning; test once after recipe freeze',
                                     'do not start finetuning under this frozen budget']}
    full=sum(window_count(row) for row in videos)
    document={'status':'awaiting_user_choice','cost_seconds_per_window_all_three_extractors':total_cost,
              'budgets':budgets,'all_splits_dense_stride1':{'windows_per_extractor':full,
                  'linear_extraction_machine_hours':full*total_cost/3600,
                  'cache_gib_with_30percent_overhead':full*total_bytes/2**30},
              'caveat':'8 windows, warmed OS cache, naive repeated decoding; linear projections, not guarantees; no finetuning/export included'}
    write_json(root/'docs/checks/budget-proposals.windows.json',document)
    print(json.dumps({name:{k:v for k,v in value.items() if k not in ('valid_matches','test_matches','stop_rules')}
                      for name,value in budgets.items()},indent=2))
    print('Dense full collection:',document['all_splits_dense_stride1'])


if __name__=='__main__':main()
