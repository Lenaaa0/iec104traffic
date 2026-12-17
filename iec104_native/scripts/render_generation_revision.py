"""Render matched-cohort comparisons without changing frozen metric definitions."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root
    before=json.loads((root/'before_evaluation/results.json').read_text());after=json.loads((root/'after_evaluation/results.json').read_text())
    assert before['metric_source_sha256']==after['metric_source_sha256'],'Evaluator changed'
    assert before['reference_sha256']==after['reference_sha256'],'Reference changed'
    for k in ['seeds','requests','scene_checkpoint_sha256','inference_runtime']:
        assert before['cohort'][k]==after['cohort'][k],k
    assert sorted((x['scene'],x['seed'],x['packets']) for x in before['cohort']['files'])==sorted((x['scene'],x['seed'],x['packets']) for x in after['cohort']['files'])
    summary=dict(runtime=after['cohort']['inference_runtime'],checkpoint=after['cohort']['scene_checkpoint_sha256'],seeds=after['cohort']['seeds'],scenes={},scan={})
    for scene in ['normal','flood']:
        entry={}
        for label,data in [('before',before),('after',after)]:
            r=data['scenes'][scene];q=[x for x in data['protocol'] if x['scene']==scene];business=sum(x['business']['observed_counts'].get('I_apdus',0) for x in q)
            counts={k:sum(x['business']['observed_counts'].get(k,0) for x in q) for k in ['interrogation_requests','clock_requests']}
            entry[label]=dict(**r['distributions']['pooled'],point_coverage_percent=100*r['points']['logical_point_coverage'],
                matched_real_point_coverage_percent=100*r['matched_point_budget']['real_snippet_coverage_p025_p50_p975'][1],
                auc=r['discriminators']['32']['models']['rf']['score']['auc'],auc_bootstrap95=r['discriminators']['32']['models']['rf']['bootstrap95']['auc'],
                semantic_passed=sum(x['semantic']['passed'] for x in q),semantic_failed=sum(x['semantic']['failed'] for x in q),semantic_unknown=sum(x['semantic']['unknown'] for x in q),
                min_semantic_percent=min(x['semantic']['rate_percent'] for x in q),min_semantic_coverage_percent=min(x['semantic']['coverage_percent'] for x in q),
                min_interaction_percent=min(x['interaction']['rate_percent'] for x in q if x['interaction']['rate_percent'] is not None),min_interaction_coverage_percent=min(x['interaction']['coverage_percent'] for x in q),
                requests=counts,requests_per_1000_I={k:1000*v/business for k,v in counts.items()},
                gap_quantiles_ms=r['distributions']['gap_quantiles_ms'],type_counts=r['distributions']['synthetic_type_counts'],object_histograms=r['object_histograms'],
                p_test=r['discriminators']['32'].get('group_label_test'),points=r['points']['generated_logical_points'])
        summary['scenes'][scene]=entry
    for label,data in [('before',before),('after',after)]:
        summary['scan'][label]=[dict(name=r['name'],zero_gap_percent=100*r['zero_gap_fraction'],gap_q_us=r['iat_us_p10_p50_p90'],rounds=r['pause_separated_batches'],unique_ports=r['distinct_destination_ports'],wire_failed=r['wire']['failed'],packets=r['packets']) for r in data['portscan']]
    (root/'comparison.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    lines=['# 当前生成器：新样本前后对比','',f"相同运行精度：`{summary['runtime']}`；共享scene.pt SHA-256：`{summary['checkpoint']}`。",'',
           '前后仅使用本轮声明的种子和请求生成的PCAP；历史试验文件不混入。原评测模块哈希、真实参考、包数、种子和权重身份逐项校验一致。','',
           '注意：若本批为INT8，它是显存受限下同精度的受控比较，不与旧BF16报告混比，也不自动代表BF16生产输出的数值成绩。','',
           '## 语义和交互','', '| 场景 | 阶段 | 通过/错误/未知APDU | 最低语义合规率 | 最低语义覆盖 | 最低交互合规率 | 最低交互覆盖 |','|---|---|---|---:|---:|---:|---:|']
    for scene,entry in summary['scenes'].items():
        for phase,r in entry.items():
            lines.append(f"| {scene} | {phase} | {r['semantic_passed']}/{r['semantic_failed']}/{r['semantic_unknown']} | {r['min_semantic_percent']:.2f}% | {r['min_semantic_coverage_percent']:.2f}% | {r['min_interaction_percent']:.2f}% | {r['min_interaction_coverage_percent']:.2f}% |")
    lines+=['','## 同一真实参考下的差异','', '| 场景 | 指标 | 修复前 | 修复后 |','|---|---|---:|---:|']
    names={'types_js':'类型JS距离','objects_js':'对象数分布JS距离（不是对象数）','type_objects_js':'联合结构JS距离','transitions_js':'消息转移JS距离','gap_ks':'时间间隔KS距离','gap_wasserstein_ms':'间隔W1（毫秒）','point_coverage_percent':'逻辑点覆盖（%）','auc':'真假判别AUC'}
    for scene,entry in summary['scenes'].items():
        for k,name in names.items():lines.append(f"| {scene} | {name} | {entry['before'][k]:.4f} | {entry['after'][k]:.4f} |")
    lines+=['','JS/KS越接近0越相似。AUC接近0.5表示该判别器难区分，接近1表示容易区分，不能转写成“真实性百分比”。正常对真实正常，洪泛对真实洪泛；二者对正常/洪泛标签的可分性由下游效用另评。','',
            '## 业务频率与时间','']
    for scene,entry in summary['scenes'].items():
        for phase,r in entry.items():lines.append(f"- {scene}/{phase}：每千I帧请求 {r['requests_per_1000_I']}；真实/生成间隔p10/p50/p90（ms）={r['gap_quantiles_ms']}；生成类型计数={r['type_counts']}。")
    lines+=['','## 端口扫描：当前v4的新样本','', '| 文件 | 阶段 | 零间隔比例 | 间隔p10/p50/p90（μs） | 暂停分隔批次数 | 不同端口 |','|---|---|---:|---|---:|---:|']
    for phase,rs in summary['scan'].items():
        for r in rs:lines.append(f"| {r['name']} | {phase} | {r['zero_gap_percent']:.3f}% | {r['gap_q_us']} | {r['rounds']} | {r['unique_ports']} |")
    lines+=['','旧portscan-model-5000.pcap早于adapter-v4，旧96.66%零间隔不作为本次基线。纯SYN扫描的IEC语义合规率不适用，不能推断开放端口探测成功率。','',
            '## 实现与限制','',
            '- 正常背景字段仍由共享模型生成。新增训练事务调度和总召唤点表遍历；控制完整性与业务覆盖分别解释。',
            '- 洪泛保持训练支持的连接模式，间隔、数值和品质由同一scene.pt预测。训练包含多种类型，固定时间测试却只有两条Type1流；没有用测试比例回填生成器。',
            '- 扫描保留模型的轮内间隔/端口采样，按训练轮次统计补轮间停顿，整数微秒累计时间。',
            '- 统计层的改进不能归因于神经权重重新训练。没有更新scene.pt，也没有两套正常/洪泛权重。',
            '- 参考捕获来源有限且在开发中已查看，当前分组统计不等于独立站点泛化。全部升降均保留，不能删去变差项目来宣称全面修好。',
            '- 输入PCAP和逐文件质量报告见before、after及对应evaluation目录；具体JSON包含逐规则错误、未知、统计区间和固定OOF预测。']
    (root/'README.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.6),layout='constrained')
    metrics=[('point_coverage_percent','Point coverage (%)'),('objects_js','Object-count JS distance'),('gap_ks','Inter-arrival KS distance')]
    for ax,(metric,title) in zip(axes,metrics):
        x=np.arange(2)
        for phase,offset,color in [('before',-.18,'#8a9bad'),('after',.18,'#167d9a')]:
            vals=[summary['scenes'][scene][phase][metric] for scene in ['normal','flood']]
            bars=ax.bar(x+offset,vals,.34,label=phase,color=color)
            ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=8)
        ax.set_xticks(x,['Normal','Flood']);ax.set_title(title);ax.set_ylim(0,(100 if metric=='point_coverage_percent' else 1)*1.12);ax.grid(axis='y',alpha=.2)
    axes[0].legend();fig.savefig(root/'comparison.png',dpi=180);plt.close(fig)
    print('Matched cohort and frozen metric assertions passed; report rendered')

if __name__=='__main__':main()
