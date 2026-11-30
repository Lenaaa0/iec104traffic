import json
from corpus import OUT,write_json
from match import checked_lookup

data=json.loads((OUT/'scores.json').read_text())
for group in ['holdout','control','validation']:
    for row in data[group]['rows']:
        row['checked_catalog_result']=checked_lookup(row['text'],row.get('query'),row['parsed'],data['catalog'])
write_json(OUT/'checked_scores.json',data)
if (OUT/'timing_check.json').exists():
    item=json.loads((OUT/'timing_check.json').read_text())
    item['checked_catalog_result']=data['holdout']['rows'][0]['checked_catalog_result']
    write_json(OUT/'timing_check.json',item)
