import asyncio,json,os,stat,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock,patch
import httpx
from credential_store import CredentialStore
from llm_backends import config,request_body,catalog,metrics,selection

def test_key():return 'sk-or-v1-'+'unit-test-private-'*4

class VaultTests(unittest.TestCase):
    def test_inkling_uses_its_own_fast_route_during_gpu_training(self):
        from llm_backends import default_selection,recovery_body
        with patch.dict(os.environ,{'ROBO_SHARED_GPU':'1','ROBO_LLM_PROVIDER_RECOVERY':'1'}), patch('llm_backends.store') as vault:
            vault.return_value.owner.return_value=test_key()
            self.assertEqual(default_selection(),{'model':'gemma26','provider':'local'})
            self.assertEqual({m['id'] for m in catalog()['models']},{'gemma26','inkling','qwen'})
            cfg=config({'model':'inkling'})
            body=request_body(cfg,{'stream':True})
            self.assertEqual(body['model'],'thinkingmachines/inkling-2-mini')
            self.assertEqual(body['provider'],{'allow_fallbacks':True,'sort':'latency'})
            self.assertIsNone(recovery_body(cfg,{}))
            with self.assertRaises(ValueError):selection({'model':'inkling','provider':'cerebras/fp16'})

    def test_qwen_nebius_remains_explicitly_pinned(self):
        with tempfile.TemporaryDirectory() as tmp:
            vault=CredentialStore(tmp);vault.store_owner(test_key())
            with patch('llm_backends.store',return_value=vault):
                cfg=config({'model':'qwen','provider':'nebius/fp4'})
                self.assertEqual(cfg['selection'],{'model':'qwen','provider':'nebius/fp4'})
                self.assertEqual(request_body(cfg,{})['provider'],{'only':['nebius/fp4'],'allow_fallbacks':False})

    def test_authenticated_encryption_permissions_and_tamper_detection(self):
        from cryptography.fernet import InvalidToken
        with tempfile.TemporaryDirectory() as tmp:
            vault=CredentialStore(Path(tmp)/'credentials');key=test_key();vault.store_owner(key)
            self.assertEqual(vault.owner(),key)
            for name in ('openrouter.enc','master.key'):
                p=vault.root/name;self.assertNotIn(key.encode(),p.read_bytes());self.assertEqual(stat.S_IMODE(p.stat().st_mode),0o600)
            sealed=vault.seal(key);tampered=sealed[:-8]+'abcdefgh'
            with self.assertRaises(InvalidToken):vault.open(tampered)
            os.chmod(vault.root/'master.key',0o644)
            with self.assertRaises(RuntimeError):vault.owner()
    def test_provider_routing_is_allowlisted_and_key_never_enters_public_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            vault=CredentialStore(tmp);vault.store_owner(test_key())
            with patch('llm_backends.store',return_value=vault):
                cfg=config({'model':'qwen','provider':'cerebras/fp16'})
                body=request_body(cfg,{'chat_template_kwargs':{'test':True},'max_completion_tokens':100,'response_format':{'type':'json_object'}})
                self.assertEqual(cfg['url'],'https://openrouter.ai/api/v1/chat/completions')
                self.assertEqual(body['provider'],{'only':['cerebras/fp16'],'allow_fallbacks':False})
                self.assertEqual(body['max_tokens'],100);self.assertNotIn('chat_template_kwargs',body)
                self.assertNotIn(test_key(),json.dumps({'catalog':catalog(),'metrics':metrics(cfg),'body':body}))
                for bad in ({'model':'unknown','provider':'local'},{'model':'qwen','provider':'https://example.invalid'},{'model':'local','provider':'cerebras/fp16'}):
                    with self.assertRaises(ValueError):selection(bad)
    def test_local_transport_never_reads_the_openrouter_key(self):
        with patch('llm_backends.store',side_effect=AssertionError('No cloud key in local mode')):
            cfg=config({'model':'local','provider':'local'})
            gemma=config({'model':'gemma12','provider':'local'})
            gemma26=config()
            self.assertEqual(gemma26['selection'],{'model':'gemma26','provider':'local'})
            self.assertEqual(gemma26['url'],'http://127.0.0.1:18826/v1/chat/completions')
        self.assertEqual(cfg['headers'],{});self.assertFalse(cfg['remote'])
        self.assertEqual(gemma['url'],'http://127.0.0.1:18812/v1/chat/completions')
        self.assertEqual(gemma['model'],'gemma-4-12b-q4');self.assertFalse(gemma['remote'])
        body=request_body(gemma,{'tools':[{'type':'function'}],'tool_choice':'auto','response_format':{'type':'json_object'}})
        self.assertNotIn('response_format',body)
        self.assertIn('tools',body)
        self.assertIn('response_format',request_body(gemma,{'tools':[{'type':'function'}],'tool_choice':'none','response_format':{'type':'json_object'}}))
        with self.assertRaises(ValueError):selection({'model':'gemma12','provider':'cerebras/fp16'})

class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_429s_recover_same_model_on_alternative_provider(self):
        from llm_backends import completion_stream
        bodies=[]
        def handle(req):
            bodies.append(json.loads(req.content))
            return httpx.Response(429 if len(bodies)<3 else 200,headers={'retry-after':'0'},content=b'')
        cfg={'remote':True,'url':'https://example.invalid','model':'test-qwen','headers':{},
             'selection':{'model':'qwen','provider':'primary'},'parameters':[]}
        metrics={}
        with patch.dict('os.environ',{'ROBO_LLM_PROVIDER_RECOVERY':'1'}),patch('llm_backends._providers',{'primary':{},'backup':{}}),patch('llm_backends.asyncio.sleep',AsyncMock()):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                async with completion_stream(client,cfg,{},metrics) as r:self.assertEqual(r.status_code,200)
        self.assertEqual(len(bodies),3)
        self.assertEqual(bodies[-1]['provider']['only'],['backup'])
        self.assertTrue(all(b['model']=='test-qwen' for b in bodies))
        self.assertTrue(metrics['llm_provider_recovery'])
        self.assertEqual(metrics['llm_rate_limit_wait_ms'],2000.)

    async def test_rate_limit_stays_on_selected_provider_by_default(self):
        from llm_backends import completion_stream
        bodies=[]
        def handle(req):
            bodies.append(json.loads(req.content));return httpx.Response(429,headers={'retry-after':'0'})
        cfg={'remote':True,'url':'https://example.invalid','model':'test-qwen','headers':{},
             'selection':{'model':'qwen','provider':'primary'},'parameters':[]}
        with patch.dict('os.environ',{},clear=True),patch('llm_backends._providers',{'primary':{},'backup':{}}),patch('llm_backends.asyncio.sleep',AsyncMock()):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                with self.assertRaises(httpx.HTTPStatusError):
                    async with completion_stream(client,cfg,{},{}):pass
        self.assertEqual(len(bodies),3)
        self.assertTrue(all(b['provider']['only']==['primary'] for b in bodies))

    async def test_two_rate_limits_then_success_with_status_and_safe_metadata(self):
        from llm_backends import completion_stream,rate_limit_notice
        bodies=[];notices=[];observed={}
        def handle(req):
            bodies.append(json.loads(req.content))
            if len(bodies)<3:
                return httpx.Response(429,headers={'retry-after':'0'},json={'error':{'metadata':{'limit_source':'upstream_provider_shared_pool'},'message':'private provider details'}})
            return httpx.Response(200,content=b'')
        cfg={'remote':True,'url':'https://example.invalid','model':'test-qwen','headers':{},
             'selection':{'model':'qwen','provider':'primary'},'parameters':[]}
        async def notify(value):notices.append(value)
        token=rate_limit_notice.set(notify)
        try:
            with patch.dict('os.environ',{},clear=True),patch('llm_backends.asyncio.sleep',AsyncMock()):
                async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                    async with completion_stream(client,cfg,{},observed) as response:self.assertEqual(response.status_code,200)
        finally:rate_limit_notice.reset(token)
        self.assertEqual(len(bodies),3)
        self.assertTrue(all(b['provider']['only']==['primary'] for b in bodies))
        self.assertEqual(observed['llm_rate_limit_retries'],2)
        self.assertEqual(observed['llm_rate_limit_wait_ms'],2000.)
        self.assertEqual([n['limit_source'] for n in notices],['upstream_provider_shared_pool']*2)
        self.assertNotIn('private provider details',json.dumps(notices))

    async def test_authentication_error_never_switches_provider(self):
        from llm_backends import completion_stream
        count=[]
        def handle(req):count.append(1);return httpx.Response(401)
        cfg={'remote':True,'url':'https://example.invalid','model':'test-qwen','headers':{},
             'selection':{'model':'qwen','provider':'primary'},'parameters':[]}
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            with self.assertRaises(httpx.HTTPStatusError):
                async with completion_stream(client,cfg,{},{}):pass
        self.assertEqual(len(count),1)
    def test_http_failure_retains_status_for_retry_without_provider_details(self):
        from llm_backends import check_response
        request=httpx.Request('POST','https://example.invalid')
        response=httpx.Response(503,request=request,text='private provider error body')
        with self.assertRaises(httpx.HTTPStatusError) as caught:check_response(response)
        self.assertEqual(caught.exception.response.status_code,503)
        self.assertNotIn('private provider',str(caught.exception))

    async def test_public_catalog_refresh_installs_alternative_endpoint_tags(self):
        import llm_backends
        data={'data':{'endpoints':[
            {'provider_name':'Cerebras','tag':'cerebras/fp16','status':0,'quantization':'fp16','supported_parameters':['tools']},
            {'provider_name':'DeepInfra','tag':'deepinfra/bf16','status':0,'quantization':'bf16','supported_parameters':['tools','response_format']},
            {'provider_name':'Disabled','tag':'disabled','status':-2,'supported_parameters':[]}]}}
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r:httpx.Response(200,json=data))) as c:
            with patch('llm_backends._providers',dict(llm_backends._providers)),patch('llm_backends._updated',-1000.):
                await llm_backends.refresh_providers(c)
                self.assertEqual(selection({'model':'qwen','provider':'deepinfra/bf16'})['provider'],'deepinfra/bf16')
                self.assertNotIn('disabled',[r['id'] for r in catalog()['providers']])
    async def test_one_rate_retry_before_speech_and_no_secret_in_stream_metadata(self):
        from bolt_director import BoltDirector
        with tempfile.TemporaryDirectory() as tmp:
            vault=CredentialStore(tmp);vault.store_owner(test_key());requests=[]
            def handle(request):
                requests.append(json.loads(request.content))
                if len(requests)==1:return httpx.Response(429,headers={'retry-after':'0'})
                packet={'provider':'Cerebras','choices':[{'delta':{'content':'(interest) Hallo!'},'finish_reason':'stop'}]}
                return httpx.Response(200,content=('data: '+json.dumps(packet)+'\n\ndata: [DONE]\n\n').encode())
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as c:
                observed={}
                with patch('llm_backends.store',return_value=vault):
                    parts=[p async for p in BoltDirector().stream(c,'Hallo',{},[],backend={'model':'qwen','provider':'cerebras/fp16'},metrics=observed)]
            self.assertEqual(len(requests),2);self.assertEqual([p.text for p in parts],['Hallo!'])
            self.assertEqual(observed['llm_rate_limit_retries'],1);self.assertEqual(observed['llm_actual_provider'],'Cerebras')
            self.assertNotIn(test_key(),json.dumps(observed));self.assertNotIn(test_key(),json.dumps(requests))
    async def test_personal_key_is_session_only_and_not_in_settings(self):
        from llm_session import LLMSession
        with tempfile.TemporaryDirectory() as tmp:
            vault=CredentialStore(tmp);vault.store_owner(test_key());ws=SimpleNamespace(send_json=AsyncMock())
            with patch('llm_session.store',return_value=vault):
                personal=test_key()+'p'
                s=LLMSession(SimpleNamespace(ws=ws));await s.command('llm:key:'+personal)
                self.assertEqual(s.settings()['key_mode'],'personal_session')
                self.assertNotIn(test_key(),json.dumps(s.settings()));self.assertNotIn(s.credential,json.dumps(s.settings()))
                self.assertEqual(vault.open(s.snapshot()['llm_credential']),personal)
                self.assertEqual(vault.owner(),test_key())
                await s.command('llm:key:clear');self.assertIsNone(s.credential)
                self.assertEqual(s.settings()['key_mode'],'server')

if __name__=='__main__':unittest.main()
