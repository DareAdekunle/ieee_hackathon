# EVALUATION ONLY: independent oracle on Test sources (plain sqlite3/json/rasterio; shares no code with qaloop/citytools). Never train or tune a model on it.
# independent oracle: raw sqlite3 + json only
import sqlite3, json, re, sys, collections, math
c=sqlite3.connect('file:data/raw/sources/SRC_022c9f4ad7d0__helsinki_graph.sqlite?mode=ro',uri=True)
N={}
for nid,oid,l,p in c.execute("select node_id,original_id,labels_json,properties_json from nodes"): N[nid]=(oid,set(json.loads(l)),json.loads(p))
E_=list(c.execute("select start_node_id,end_node_id,relationship_type from edges"))
has=lambda L:[k for k,v in N.items() if L in v[1]]
o={}
for L in ['Building','OsmBuilding','OsmFeature','OsmRoad','OsmFurniture','OsmPOI','OsmVegetation','OsmLandUse','OsmWater','GeometrySolid']: o['n_'+L]=len(has(L))
B=has('Building'); o['norm_ids']=len({re.sub(r'__.*$','',N[k][0]) for k in B}); o['raw_ids']=len({N[k][0] for k in B})
roads=has('OsmRoad'); o['road_types']=dict(collections.Counter(str(N[k][2].get('osm_type')) for k in roads))
enr=[e for e in E_ if e[2]=='ENRICHED_BY']; o['enr_edges']=len(enr)
o['enr_bld']=len({e[0] for e in enr if 'Building' in N[e[0]][1]}); o['enr_osm']=len({e[1] for e in enr})
o['enr_pct']=round(o['enr_bld']/o['n_Building']*100,2)
def tags(p):
    try: t=json.loads(p.get('other_tags') or '{}'); return t if isinstance(t,dict) else {}
    except Exception: return {}
o['street_lamp']=sum(1 for k in roads if N[k][2].get('osm_highway')=='street_lamp')
mh=[N[k][2].get('measured_height') for k in B]
vals=[float(x) for x in mh if x not in (None,'')]
o['mh_mean']=round(sum(vals)/len(vals),2); o['mh_n']=len(vals); o['mh_missing']=len(B)-len(vals)
foc=[k for k in B if N[k][2].get('katuosoite')=='Lautatarhankatu 10']; o['focus']=len(foc)
fp=N[foc[0]][2]
o['focus_props']={k:fp.get(k) for k in ['measured_height','kerroksia','valmistunut','creation_date','osm_building_levels','highestroof','groundlevel','lowestroof','osm_match_count']}
tgt=[e[1] for e in enr if e[0]==foc[0]]; o['focus_osm']=tgt
o['focus_osm_shared']=[len({e[0] for e in enr if e[1]==t}) for t in tgt]
ds=has('Dataset')[0]; o['ds']={k:N[ds][2].get(k) for k in N[ds][2] if 'bbox' in k.lower() or 'extent' in k.lower()}
bx=[N[k][2].get('bbox') for k in B if N[k][2].get('bbox')]
o['bld_bbox_n']=len(bx)
o['bld_extent']=[min(b[0] for b in bx),min(b[1] for b in bx),max(b[2] for b in bx),max(b[3] for b in bx)]
# vegetation, osm_building levels
o['veg']=len(has('OsmVegetation'))
# osm relation ids
for rid in ['64489','76186']:
    ks=[k for k in N if str(N[k][2].get('osm_id'))==rid or N[k][0].endswith('/'+rid) or N[k][0].endswith(':'+rid)]
    o['rel_'+rid]=[(k,sorted(N[k][1]),{a:N[k][2].get(a) for a in ['name','osm_type','bbox','other_tags','fee','access']}) for k in ks][:3]
json.dump(o,open(sys.argv[1],'w'),indent=1,default=str)
print(json.dumps(o,indent=1,default=str)[:6000])
