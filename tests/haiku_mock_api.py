import json, re
from aiohttp import web
D='/tmp/haiku_mock_test/'; B={}; polls={}; N=[0]
async def create(r):
    assert r.headers['x-api-key']=='test' and r.headers['anthropic-version']=='2026-10-21'
    d=await r.json(); i=f'msgbatch_{N[0]}'; N[0]+=1; B[i]=d['requests']; json.dump(d,open(f'{D}{i}.json','w'))
    for q in d['requests']: assert re.fullmatch(r'[a-zA-Z0-9_-]{1,64}',q['custom_id'])
    return web.json_response({'id':i,'processing_status':'in_progress'})
async def get(r):
    i=r.match_info['i']; polls[i]=polls.get(i,0)+1; done=polls[i]>1
    return web.json_response({'id':i,'processing_status':'ended' if done else 'in_progress','request_counts':{'processing':1},'results_url':f'http://127.0.0.1:8123/res/{i}' if done else None})
async def res(r):
    out=[]
    for k,q in enumerate(reversed(B[r.match_info['i']])):
        t=q['params']['messages'][0]['content']; name=re.search(r'name "(.*)"\. For',t)[1]; nums=[int(x) for x in re.findall(r'^(\d+)\. ',t,re.M)]
        body={'things':[{'number':n,'passages':[f'{name} new passage {j} for {n} '+'word '*20 for j in range(3)]+['too short']} for n in nums]+[{'number':0,'passages':['bad '*30]},{'number':99,'passages':['bad '*30]}]}
        if k==0: out.append({'custom_id':q['custom_id'],'result':{'type':'errored','error':{}}}); continue
        out.append({'custom_id':q['custom_id'],'result':{'type':'succeeded','message':{'stop_reason':'max_tokens' if k==1 else 'end_turn','usage':{'input_tokens':500,'output_tokens':300},'content':[{'type':'thinking','thinking':''},{'type':'text','text':json.dumps(body)[:40 if k==1 else None]}]}}})
    return web.Response(text='\n'.join(map(json.dumps,out)))
a=web.Application(client_max_size=1<<30); a.add_routes([web.post('/v1/messages/batches',create),web.get('/v1/messages/batches/{i}',get),web.get('/res/{i}',res)])
web.run_app(a,host='127.0.0.1',port=8123,print=None)
