from __future__ import annotations

import logging
import time
import threading
from collections import Counter
from pathlib import Path

from flask import Flask, jsonify, render_template_string, request

DEFAULT_CONNECTOR = r"C:/Users/User/PycharmProjects/pythonProject/models/clip/ltx-2.3-22b-distilled_embeddings_connectors.safetensors"
DEFAULT_GGUF = r"C:/Users/User/PycharmProjects/pythonProject/models/diffusion_models/ltx-2.3-22b-distilled-1.1-Q3_K_S.gguf"
DEFAULT_GEMMA = r"C:/Users/User/PycharmProjects/pythonProject/models/clip/gemma-3-12b-it-Q3_K_S.gguf"
app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="[LTX23-PROJECTION-SCHEMA] %(levelname)s: %(message)s")
log = logging.getLogger("LTX23ProjectionSchema")

BETA_SAMPLER_PROGRESS = {"running": False, "percent": 0.0, "stage": "Ready", "step": "", "block": "", "elapsed": "", "eta_seconds": None}
BETA_SAMPLER_PROGRESS_LOCK = threading.Lock()

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LTX-2.3 V2 Projection Schema Test</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,Arial,sans-serif;background:#101319;color:#e8edf5}
body{margin:0;padding:30px 18px}.wrap{max-width:900px;margin:auto}h1{font-size:25px;margin:0 0 8px}
.sub,.note{color:#9ba8b8;line-height:1.5}.panel{background:#191f29;border:1px solid #303a49;border-radius:13px;padding:20px;margin:16px 0}
label{display:block;font-size:13px;color:#bdc8d7;margin:12px 0 6px}
input{box-sizing:border-box;width:100%;background:#10151d;color:#e8edf5;border:1px solid #394657;border-radius:8px;padding:10px}
button{background:#d8e5f6;color:#17202c;border:0;border-radius:8px;padding:12px 18px;font-weight:700;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d1117;padding:16px;border-radius:8px;min-height:90px;color:#cbd8e8}
.head{display:flex;justify-content:space-between;align-items:center;gap:12px}.note{font-size:12px}
</style></head><body><main class="wrap">
<h1>LTX-2.3 · V2 Projection Schema Test</h1>
<p class="sub">Validates the LTX-2.3 V2 dual-projection schema from the safetensors header only. No Gemma inference, CUDA, tensor payload loading, or production changes.</p>
<section class="panel">
<label for="gemma">LTX-2.3 Gemma GGUF</label>
<input id="gemma" value="C:/Users/User/PycharmProjects/pythonProject/models/clip/gemma-3-12b-it-Q3_K_S.gguf">
<p class="note">Runs a short real Gemma prompt, captures all 49 hidden layers, and validates V2 feature preparation. Uses 15 GPU layers; no projection weights or connector blocks are loaded in this isolated test.</p>
<button id="gemmaRun" onclick="runBetaGemmaCaptureTest()">Test real Gemma V2 capture</button>
<label for="connector">LTX-2.3 embeddings connector checkpoint</label>
<input id="connector" value="C:/Users/User/PycharmProjects/pythonProject/models/clip/ltx-2.3-22b-distilled_embeddings_connectors.safetensors">
<p class="note">Checks model_version and the exact video/audio projection keys, shapes, and BF16 dtype. No full tensor listing.</p>
<button id="run" onclick="runTest()">Validate V2 projection schema</button>
</section>
<section class="panel">
<strong>GGUF connector-weight header test</strong>
<label for="gguf">LTX-2.3 distilled GGUF</label>
<input id="gguf" value="C:/Users/User/PycharmProjects/pythonProject/models/diffusion_models/ltx-2.3-22b-distilled-1.1-Q3_K_S.gguf">
<p class="note">Reads tensor names and shapes only. No tensor payloads, CUDA, or disk writes.</p>
<button id="ggufRun" onclick="runGgufTest()">Inspect GGUF connector weights</button>
<button id="schemaRun" onclick="runConnectorSchemaTest()" style="margin-left:8px">Validate full connector schema</button>
<button id="runtimeRun" onclick="runRuntimeCompatibilityTest()" style="margin:8px 0 0">Compare standalone runtime</button>
<button id="mappingRun" onclick="runConnectorMappingTest()" style="margin:8px 0 0 8px">Validate GGUF weight mapping</button>
<button id="payloadRun" onclick="runConnectorPayloadTest()" style="margin:8px 0 0 8px">Dequantize connector payloads</button>
<button id="loadRun" onclick="runConnectorLoadTest()" style="margin:8px 0 0 8px">Test beta weight loading</button>
<button id="forwardRun" onclick="runConnectorForwardTest()" style="margin:8px 0 0 8px">Test beta connector forward pass</button>
<button id="stackRun" onclick="runConnectorStackTest()" style="margin:8px 0 0 8px">Test full 8-block beta stack</button>
<button id="registerRun" onclick="runConnectorRegisterTest()" style="margin:8px 0 0 8px">Test beta register tokens</button>
<button id="projectionRun" onclick="runBetaProjectionTest()" style="margin:8px 0 0 8px">Test beta V2 projections</button>
<button id="pipelineRun" onclick="runBetaConditioningPipelineTest()" style="margin:8px 0 0 8px">Test beta conditioning pipeline</button>
<button id="realPipelineRun" onclick="runBetaRealConditioningPipelineTest()" style="margin:8px 0 0 8px">Test real Gemma → V2 conditioning</button>
<button id="realRegisterRun" onclick="runBetaRealConditioningRegistersTest()" style="margin:8px 0 0 8px">Test real Gemma → V2 + registers (1024 tokens)</button>
<button id="cudaConditioningRun" onclick="runBetaCudaConditioningTest()" style="margin:8px 0 0 8px">Test production CUDA conditioning path</button>
<button id="samplerRun" onclick="runBetaSamplerSmokeTest()" style="margin:8px 0 0 8px">Run actual 8-step CUDA sampler test</button>
<div id="samplerProgress" style="margin-top:14px;display:none"><div style="display:flex;justify-content:space-between;gap:12px;font-size:13px;color:#bdc8d7"><strong id="samplerProgressStage">Preparing…</strong><span id="samplerProgressPct">0%</span></div><div style="height:10px;background:#0d1117;border-radius:8px;overflow:hidden;margin:8px 0"><div id="samplerProgressBar" style="height:100%;width:0%;background:#78a9e8;transition:width .2s"></div></div><div id="samplerProgressDetail" class="note">Waiting for sampler…</div></div>
</section>
<section class="panel"><strong>Beta VAE architecture compatibility</strong>
<label for="betaVideoVae">LTX-2.3 video VAE checkpoint</label>
<input id="betaVideoVae" value="C:/Users/User/PycharmProjects/pythonProject/models/vae/ltx-2.3-22b-distilled_video_vae.safetensors">
<label for="betaAudioVae">LTX-2.3 audio VAE checkpoint</label>
<input id="betaAudioVae" value="C:/Users/User/PycharmProjects/pythonProject/models/vae/ltx-2.3-22b-distilled_audio_vae.safetensors">
<p class="note">Builds both standalone VAE architectures on PyTorch meta device and compares every checkpoint tensor key and shape. No tensor payloads, CUDA allocation, disk writes, or production changes.</p>
<button id="betaVaeRun" onclick="runBetaVaeSchemaTest()">Validate LTX-2.3 beta VAE schemas</button>
<button id="betaVaePayloadRun" onclick="runBetaVaePayloadTest()" style="margin:8px 0 0">Read and validate VAE payloads</button>
<button id="betaVaeLoadRun" onclick="runBetaVaeLoadTest()" style="margin:8px 0 0">Test beta VAE weight loading</button>
<p class="note">Runs tiny synthetic video/audio encode → decode smoke tests on CUDA, one VAE at a time. No files are saved.</p>
<button id="betaVaeRoundtripRun" onclick="runBetaVaeRoundtripTest()" style="margin:8px 0 0">Test beta VAE encode → decode</button>
<button id="fullDecodeRun" onclick="runBetaFullDecodeTest()" style="margin:8px 0 0">Run 8-step sampler → video/audio VAE decode</button>
</section>
<section class="panel"><div class="head"><strong>Test report</strong><button onclick="copyAll()">Copy all</button></div><pre id="report">Ready.</pre><p class="note" id="status"></p></section>
</main><script>
let fullReport="";
async function runTest(){
 const button=document.getElementById("run"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Checking projection schema…";report.textContent="Reading safetensors header…";
 try{const response=await fetch("/api/test/projection-schema",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({connector_path:document.getElementById("connector").value})});
 const body=await response.text();
 let result;
 try{result=JSON.parse(body);}
 catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON. Check that the updated debug_app.py is running. Response: "+body.slice(0,180).replace(/\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Inspect connector checkpoint";}
}
async function runGgufTest(){
 const button=document.getElementById("ggufRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Reading GGUF header…";report.textContent="Inspecting tensor descriptors…";
 try{const response=await fetch("/api/test/gguf-connectors",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Inspect GGUF connector weights";}
}
async function runConnectorSchemaTest(){
 const button=document.getElementById("schemaRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Validating connector schema…";report.textContent="Checking all connector blocks and tensor shapes…";
 try{const response=await fetch("/api/test/gguf-connector-schema",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Validate full connector schema";}
}
async function runRuntimeCompatibilityTest(){
 const button=document.getElementById("runtimeRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Comparing runtime architecture…";report.textContent="Comparing GGUF block schema with the standalone module on PyTorch meta device…";
 try{const response=await fetch("/api/test/gguf-runtime-compatibility",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Compare standalone runtime";}
}
async function runConnectorMappingTest(){
 const button=document.getElementById("mappingRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Validating weight mapping…";report.textContent="Comparing every GGUF connector tensor with beta runtime parameter names and shapes on meta device…";
 try{const response=await fetch("/api/test/gguf-connector-weight-mapping",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Validate GGUF weight mapping";}
}
async function runConnectorPayloadTest(){
 const button=document.getElementById("payloadRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Dequantizing connector payloads…";report.textContent="Reading and dequantizing connector tensors one at a time on CPU (bounded per tensor)…";
 try{const response=await fetch("/api/test/gguf-connector-payloads",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Dequantize connector payloads";}
}
async function runConnectorLoadTest(){
 const button=document.getElementById("loadRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Testing beta weight loading…";report.textContent="Loading each connector block on CPU, one block at a time…";
 try{const response=await fetch("/api/test/gguf-connector-weight-load",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test beta weight loading";}
}
async function runConnectorForwardTest(){
 const button=document.getElementById("forwardRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Running beta forward test…";report.textContent="Loading checkpoint block 0 and running a short CPU forward pass…";
 try{const response=await fetch("/api/test/beta-connector-forward",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test beta connector forward pass";}
}
async function runConnectorStackTest(){
 const button=document.getElementById("stackRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Running 8-block beta stack…";report.textContent="Loading all eight real connector blocks per modality and running an 8-token CPU forward pass…";
 try{const response=await fetch("/api/test/beta-connector-stack",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test full 8-block beta stack";}
}
async function runConnectorRegisterTest(){
 const button=document.getElementById("registerRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Testing register tokens…";report.textContent="Loading actual register tensors and checking 1024-token expansion on CPU…";
 try{const response=await fetch("/api/test/beta-connector-registers",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test beta register tokens";}
}
async function runBetaConditioningPipelineTest(){
 const button=document.getElementById("pipelineRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Testing conditioning pipeline…";report.textContent="Running actual V2 projections followed by actual GGUF connector stacks on CPU…";
 try{const response=await fetch("/api/test/beta-conditioning-pipeline",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({connector_path:document.getElementById("connector").value,gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test beta conditioning pipeline";}
}
async function runBetaRealConditioningRegistersTest(){
 const button=document.getElementById("realRegisterRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Running 1024-token registered conditioning…";report.textContent="Capturing Gemma, projecting both modalities, loading actual registers, then running both full 8-block stacks on CPU…";
 try{const response=await fetch("/api/test/beta-real-conditioning-registers",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gemma_path:document.getElementById("gemma").value,connector_path:document.getElementById("connector").value,gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test real Gemma → V2 + registers (1024 tokens)";}
}
async function runBetaSamplerSmokeTest(){
 const button=document.getElementById("samplerRun"),report=document.getElementById("report"),panel=document.getElementById("samplerProgress");
 const stage=document.getElementById("samplerProgressStage"),pct=document.getElementById("samplerProgressPct"),bar=document.getElementById("samplerProgressBar"),detail=document.getElementById("samplerProgressDetail");
 button.disabled=true;button.textContent="Running 8-step CUDA sampler…";panel.style.display="block";bar.style.width="0%";pct.textContent="0%";stage.textContent="Starting…";detail.textContent="Loading actual Gemma conditioning and preparing the 8-step AV sampler.";
 report.textContent="Running eight complete denoising steps across all 48 actual transformer blocks per step. Tiny in-memory AV latents; no VAE or output files.";
 let poller=null;
 try{
  poller=setInterval(async()=>{try{const r=await fetch("/api/test/beta-cuda-sampler-progress");if(!r.ok)return;const p=await r.json();const value=Math.max(0,Math.min(100,Number(p.percent)||0));bar.style.width=value.toFixed(1)+"%";pct.textContent=value.toFixed(1)+"%";stage.textContent=p.stage||"Running…";detail.textContent=[p.step,p.block,p.elapsed,p.eta_seconds==null?"ETA calculating":"ETA "+Math.ceil(p.eta_seconds)+"s"].filter(Boolean).join(" · ");}catch(_){ }},500);
  const response=await fetch("/api/test/beta-cuda-sampler-smoke",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gemma_path:document.getElementById("gemma").value,connector_path:document.getElementById("connector").value,gguf_path:document.getElementById("gguf").value,prompt:"A red boat crossing a calm lake."})});
  const body=await response.text();let result;try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
  fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;bar.style.width=result.result==="PASS"?"100%":bar.style.width;pct.textContent=result.result==="PASS"?"100%":pct.textContent;stage.textContent=result.result==="PASS"?"Completed":"Test failed";detail.textContent="8 steps · 384 transformer block executions · "+(result.total_seconds||"?")+"s total";
 }catch(error){fullReport=String(error);report.textContent=fullReport;stage.textContent="Test failed";detail.textContent=String(error);}
 finally{if(poller!==null)clearInterval(poller);button.disabled=false;button.textContent="Run actual 8-step CUDA sampler test";}
}
async function runBetaCudaConditioningTest(){
 const button=document.getElementById("cudaConditioningRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Running production CUDA conditioning…";
 report.textContent="Capturing actual Gemma features, then running chunked CUDA projections and block-swapped CUDA connectors…";
 try{
  const response=await fetch("/api/test/beta-cuda-conditioning",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gemma_path:document.getElementById("gemma").value,connector_path:document.getElementById("connector").value,gguf_path:document.getElementById("gguf").value})});
  const body=await response.text();let result;
  try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\s+/g," "));}
  fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;
 }catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test production CUDA conditioning path";}
}
async function runBetaRealConditioningPipelineTest(){
 const button=document.getElementById("realPipelineRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Running real Gemma conditioning…";report.textContent="Capturing Gemma layers, then running actual V2 projections and both 8-block connectors on CPU…";
 try{const response=await fetch("/api/test/beta-real-conditioning-pipeline",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gemma_path:document.getElementById("gemma").value,connector_path:document.getElementById("connector").value,gguf_path:document.getElementById("gguf").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test real Gemma → V2 conditioning";}
}
async function runBetaProjectionTest(){
 const button=document.getElementById("projectionRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Testing V2 projections…";report.textContent="Loading and running actual video/audio aggregate projections one at a time on CPU…";
 try{const response=await fetch("/api/test/beta-v2-projections",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({connector_path:document.getElementById("connector").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test beta V2 projections";}
}
async function runBetaGemmaCaptureTest(){
 const button=document.getElementById("gemmaRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Running real Gemma capture…";report.textContent="Loading Gemma GGUF and capturing 49 hidden layers…";
 try{const response=await fetch("/api/test/beta-gemma-v2-capture",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gemma_path:document.getElementById("gemma").value})});
 const body=await response.text();let result;
 try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
 fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;}
 catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test real Gemma V2 capture";}
}
async function runBetaVaeSchemaTest(){
 const button=document.getElementById("betaVaeRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Checking beta VAE schemas…";report.textContent="Building video/audio VAE model graphs on meta device and comparing checkpoint headers…";
 try{
  const response=await fetch("/api/test/beta-vae-schema",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({video_vae_path:document.getElementById("betaVideoVae").value,audio_vae_path:document.getElementById("betaAudioVae").value})});
  const body=await response.text();let result;
  try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\s+/g," "));}
  fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;
 }catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Validate LTX-2.3 beta VAE schemas";}
}
async function runBetaVaePayloadTest(){
 const button=document.getElementById("betaVaePayloadRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Reading VAE payloads…";report.textContent="Reading every safetensors tensor one at a time on CPU and checking finite values…";
 try{
  const response=await fetch("/api/test/beta-vae-payloads",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({video_vae_path:document.getElementById("betaVideoVae").value,audio_vae_path:document.getElementById("betaAudioVae").value})});
  const body=await response.text();let result;
  try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
  fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;
 }catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Read and validate VAE payloads";}
}
async function runBetaVaeLoadTest(){
 const button=document.getElementById("betaVaeLoadRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Loading beta VAE weights…";report.textContent="Loading actual video/audio checkpoint tensors into CPU beta model graphs one modality at a time…";
 try{
  const response=await fetch("/api/test/beta-vae-load",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({video_vae_path:document.getElementById("betaVideoVae").value,audio_vae_path:document.getElementById("betaAudioVae").value})});
  const body=await response.text();let result;
  try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
  fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;
 }catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test beta VAE weight loading";}
}
async function runBetaFullDecodeTest(){
 const button=document.getElementById("fullDecodeRun"),report=document.getElementById("report"),panel=document.getElementById("samplerProgress");
 const stage=document.getElementById("samplerProgressStage"),pct=document.getElementById("samplerProgressPct"),bar=document.getElementById("samplerProgressBar"),detail=document.getElementById("samplerProgressDetail");
 button.disabled=true;button.textContent="Running sampler → VAE decode…";panel.style.display="block";bar.style.width="0%";pct.textContent="0%";stage.textContent="Starting…";detail.textContent="Real Gemma conditioning → 8 distilled steps → sequential video/audio VAE decode.";
 report.textContent="Running actual Gemma conditioning and all 48 transformer blocks for eight distilled steps, then decoding both AV outputs with the beta VAEs. Tiny in-memory latents; no files saved.";
 let poller=null;
 try{
  poller=setInterval(async()=>{try{const r=await fetch("/api/test/beta-cuda-sampler-progress");if(!r.ok)return;const p=await r.json();const value=Math.max(0,Math.min(100,Number(p.percent)||0));bar.style.width=value.toFixed(1)+"%";pct.textContent=value.toFixed(1)+"%";stage.textContent=p.stage||"Running…";detail.textContent=[p.step,p.block,p.elapsed,p.eta_seconds==null?"ETA calculating":"ETA "+Math.ceil(p.eta_seconds)+"s"].filter(Boolean).join(" · ");}catch(_){ }},500);
  const response=await fetch("/api/test/beta-full-av-decode",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({gemma_path:document.getElementById("gemma").value,connector_path:document.getElementById("connector").value,gguf_path:document.getElementById("gguf").value,video_vae_path:document.getElementById("betaVideoVae").value,audio_vae_path:document.getElementById("betaAudioVae").value})});
  const body=await response.text();let result;try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
  fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;bar.style.width=result.result==="PASS"?"100%":bar.style.width;pct.textContent=result.result==="PASS"?"100%":pct.textContent;stage.textContent=result.result==="PASS"?"Completed":"Test failed";detail.textContent="8 distilled steps · 384 block executions · AV VAE decode · "+(result.total_seconds||"?")+"s total";
 }catch(error){fullReport=String(error);report.textContent=fullReport;stage.textContent="Test failed";detail.textContent=String(error);}
 finally{if(poller!==null)clearInterval(poller);button.disabled=false;button.textContent="Run 8-step sampler → video/audio VAE decode";}
}

async function runBetaVaeRoundtripTest(){
 const button=document.getElementById("betaVaeRoundtripRun"),report=document.getElementById("report");
 button.disabled=true;button.textContent="Running beta VAE round trips…";report.textContent="Running tiny video and audio encode/decode tests sequentially on CUDA…";
 try{
  const response=await fetch("/api/test/beta-vae-roundtrip",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({video_vae_path:document.getElementById("betaVideoVae").value,audio_vae_path:document.getElementById("betaAudioVae").value})});
  const body=await response.text();let result;
  try{result=JSON.parse(body);}catch(_){throw new Error("Server returned HTTP "+response.status+" instead of JSON: "+body.slice(0,160).replace(/\\s+/g," "));}
  fullReport=JSON.stringify(result,null,2);report.textContent=fullReport;
 }catch(error){fullReport=String(error);report.textContent=fullReport;}
 finally{button.disabled=false;button.textContent="Test beta VAE encode → decode";}
}
async function copyAll(){const value=fullReport||document.getElementById("report").textContent;
 try{await navigator.clipboard.writeText(value);document.getElementById("status").textContent="Copied.";}
 catch(e){document.getElementById("status").textContent="Clipboard unavailable.";}}
</script></body></html>"""


def _inspect_checkpoint(path: Path) -> dict:
    from safetensors import safe_open

    if not path.is_file():
        raise FileNotFoundError(f"Connector checkpoint not found: {path}")

    expected = {
        "text_embedding_projection.audio_aggregate_embed.weight": [2048, 188160],
        "text_embedding_projection.audio_aggregate_embed.bias": [2048],
        "text_embedding_projection.video_aggregate_embed.weight": [4096, 188160],
        "text_embedding_projection.video_aggregate_embed.bias": [4096],
    }
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        metadata = sf.metadata() or {}
        keys = set(sf.keys())
        projection_results = {}
        for key, expected_shape in expected.items():
            if key not in keys:
                projection_results[key] = {"present": False, "expected_shape": expected_shape}
                continue
            view = sf.get_slice(key)
            actual_shape = list(view.get_shape())
            actual_dtype = str(view.get_dtype()).lower()
            projection_results[key] = {
                "present": True,
                "shape": actual_shape,
                "dtype": actual_dtype,
                "shape_ok": actual_shape == expected_shape,
                "bf16_ok": "bfloat16" in actual_dtype or "bf16" in actual_dtype,
            }

        model_version = metadata.get("model_version")
        schema_ok = (
            model_version == "2.3.0"
            and all(item.get("present") and item.get("shape_ok") and item.get("bf16_ok")
                    for item in projection_results.values())
        )
        connector_tensor_count = sum(
            1 for key in keys
            if "connector" in key.lower() or "register" in key.lower()
        )

    return {
        "model_version": model_version,
        "metadata_keys": sorted(metadata.keys()),
        "metadata_values_omitted": True,
        "tensor_count": len(keys),
        "projection_schema": projection_results,
        "projection_schema_ok": schema_ok,
        "connector_related_tensor_count": connector_tensor_count,
    }


def _inspect_gguf_connectors(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    try:
        from gguf import GGUFReader
    except ImportError as exc:
        raise RuntimeError("Python package 'gguf' is not installed in this environment") from exc

    reader = GGUFReader(str(path), mode="r")
    tensors = reader.tensors
    names = [str(tensor.name) for tensor in tensors]
    shapes = {str(tensor.name): [int(v) for v in tensor.shape] for tensor in tensors}
    lower = {name: name.lower() for name in names}
    video_terms = ("video_embeddings_connector", "video_embedding_connector", "video_connector")
    audio_terms = ("audio_embeddings_connector", "audio_embedding_connector", "audio_connector")
    video = [name for name in names if any(term in lower[name] for term in video_terms)]
    audio = [name for name in names if any(term in lower[name] for term in audio_terms)]
    registers = [name for name in names if "register" in lower[name]]
    examples = []
    for group, group_names in (("video", video), ("audio", audio), ("register", registers)):
        for name in group_names[:2]:
            examples.append({"group": group, "name": name[:150], "shape": shapes[name]})
    version = None
    if "general.version" in reader.fields:
        version = int(reader.fields["general.version"].contents[0])
    return {
        "gguf_version": version,
        "tensor_count": len(tensors),
        "video_connector_tensor_count": len(video),
        "audio_connector_tensor_count": len(audio),
        "register_tensor_count": len(registers),
        "video_connector_found": bool(video),
        "audio_connector_found": bool(audio),
        "examples": examples,
    }



def _inspect_gguf_connector_schema(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    try:
        from gguf import GGUFReader
    except ImportError as exc:
        raise RuntimeError("Python package 'gguf' is not installed in this environment") from exc

    reader = GGUFReader(str(path), mode="r")
    expected_suffixes = {
        "attn1.k_norm.weight": lambda w: [w],
        "attn1.q_norm.weight": lambda w: [w],
        "attn1.to_gate_logits.bias": lambda w: [32],
        "attn1.to_gate_logits.weight": lambda w: [w, 32],
        "attn1.to_k.bias": lambda w: [w],
        "attn1.to_k.weight": lambda w: [w, w],
        "attn1.to_out.0.bias": lambda w: [w],
        "attn1.to_out.0.weight": lambda w: [w, w],
        "attn1.to_q.bias": lambda w: [w],
        "attn1.to_q.weight": lambda w: [w, w],
        "attn1.to_v.bias": lambda w: [w],
        "attn1.to_v.weight": lambda w: [w, w],
        "ff.net.0.proj.bias": lambda w: [w * 4],
        "ff.net.0.proj.weight": lambda w: [w, w * 4],
        "ff.net.2.bias": lambda w: [w],
        "ff.net.2.weight": lambda w: [w * 4, w],
    }
    prefixes = {
        "video": ("video_embeddings_connector", 4096),
        "audio": ("audio_embeddings_connector", 2048),
    }
    tensor_map = {str(t.name): t for t in reader.tensors}
    results = {}
    all_ok = True

    for group, (prefix, width) in prefixes.items():
        block_data = {}
        register_name = f"{prefix}.learnable_registers"
        register = tensor_map.get(register_name)
        register_shape = [int(v) for v in register.shape] if register is not None else None
        marker = prefix + ".transformer_1d_blocks."
        for name, tensor in tensor_map.items():
            if not name.startswith(marker):
                continue
            tail = name[len(marker):]
            block_text, sep, suffix = tail.partition(".")
            if sep and block_text.isdigit():
                block_data.setdefault(int(block_text), {})[suffix] = tensor

        missing_counts = {}
        unexpected_counts = {}
        shape_mismatches = {}
        blocks_ok = 0
        checked_blocks = sorted(block_data)
        for block_index in range(8):
            tensors = block_data.get(block_index, {})
            missing = set(expected_suffixes) - set(tensors)
            unexpected = set(tensors) - set(expected_suffixes)
            for key in missing:
                missing_counts[key] = missing_counts.get(key, 0) + 1
            for key in unexpected:
                unexpected_counts[key] = unexpected_counts.get(key, 0) + 1
            block_ok = not missing and not unexpected and len(tensors) == 16
            for suffix, expected_shape in expected_suffixes.items():
                tensor = tensors.get(suffix)
                if tensor is None:
                    continue
                actual = [int(v) for v in tensor.shape]
                expected = expected_shape(width)
                if actual != expected:
                    entry = shape_mismatches.setdefault(
                        suffix, {"expected": expected, "actual_example": actual, "blocks_affected": 0}
                    )
                    entry["blocks_affected"] += 1
                    block_ok = False
            if block_ok:
                blocks_ok += 1

        register_ok = register_shape == [width, 128]
        group_ok = register_ok and checked_blocks == list(range(8)) and blocks_ok == 8
        results[group] = {
            "width": width,
            "register_shape": register_shape,
            "register_shape_ok": register_ok,
            "block_count": len(block_data),
            "blocks_checked": len(checked_blocks),
            "blocks_ok": blocks_ok,
            "schema_ok": group_ok,
            **({"missing_keys": [{"key": k, "blocks": v} for k, v in sorted(missing_counts.items())[:4]]} if missing_counts else {}),
            **({"unexpected_keys": [{"key": k, "blocks": v} for k, v in sorted(unexpected_counts.items())[:4]]} if unexpected_counts else {}),
            **({"shape_mismatches": [{"key": k, **v} for k, v in sorted(shape_mismatches.items())[:4]]} if shape_mismatches else {}),
        }
        all_ok = all_ok and group_ok

    return {
        "tensor_count": len(reader.tensors),
        "video": results["video"],
        "audio": results["audio"],
        "connector_schema_ok": all_ok,
    }


@app.get("/")
def index():
    return render_template_string(PAGE)


@app.get("/api/health")
def health():
    return jsonify({"app": "LTX-2.3 connector diagnostics",
                    "test_id": "LTX23-PROJECTION-SCHEMA-001",
                    "disk_writes": False})


@app.post("/api/test/projection-schema")
def connector_inventory_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("connector_path", DEFAULT_CONNECTOR))).expanduser()
        inventory = _inspect_checkpoint(path)
        return jsonify({
            "test_id": "LTX23-CONNECTOR-INVENTORY-001",
            "result": "PASS" if inventory["projection_schema_ok"] else "FAIL",
            **inventory,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Projection schema validation failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-CONNECTOR-INVENTORY-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False
        }), 500


@app.post("/api/test/gguf-connectors")
def gguf_connector_header_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        inventory = _inspect_gguf_connectors(path)
        found = inventory["video_connector_found"] and inventory["audio_connector_found"]
        return jsonify({
            "test_id": "LTX23-GGUF-CONNECTOR-HEADER-001",
            "result": "PASS" if found else "INCOMPLETE",
            **inventory,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("GGUF connector header test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-GGUF-CONNECTOR-HEADER-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500



@app.post("/api/test/gguf-connector-schema")
def gguf_connector_schema_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        inventory = _inspect_gguf_connector_schema(path)
        return jsonify({
            "test_id": "LTX23-GGUF-CONNECTOR-SCHEMA-001",
            "result": "PASS" if inventory["connector_schema_ok"] else "FAIL",
            **inventory,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("GGUF connector schema validation failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-GGUF-CONNECTOR-SCHEMA-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


def _compare_gguf_runtime_compatibility(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    try:
        import torch
        from gguf import GGUFReader
        import importlib.util
    except ImportError as exc:
        raise RuntimeError(f"Required diagnostic dependency is unavailable: {exc.name}") from exc

    runtime_path = Path(__file__).parent / "beta_runtime" / "embeddings_connector.py"
    if not runtime_path.is_file():
        raise FileNotFoundError(f"Standalone connector module not found: {runtime_path}")
    spec = importlib.util.spec_from_file_location("ltx23_runtime_connector_diagnostic", runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load standalone connector module for architecture inspection")
    runtime_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime_module)

    reader = GGUFReader(str(path), mode="r")
    tensor_map = {str(t.name): t for t in reader.tensors}
    modalities = {
        "video": {"prefix": "video_embeddings_connector", "width": 4096, "heads": 32, "head_dim": 128},
        "audio": {"prefix": "audio_embeddings_connector", "width": 2048, "heads": 32, "head_dim": 64},
    }
    results = {}
    all_compatible = True

    for modality, cfg in modalities.items():
        prefix = cfg["prefix"]
        module = runtime_module.StandaloneEmbeddings1DConnector(
            attention_head_dim=cfg["head_dim"],
            num_attention_heads=cfg["heads"],
            num_layers=8,
            positional_embedding_max_pos=[4096],
            num_learnable_registers=128,
            dtype=torch.float16,
            device=torch.device("meta"),
        )
        runtime_state = {
            key: [int(v) for v in tensor.shape]
            for key, tensor in module.state_dict().items()
        }
        del module

        block_reports = []
        all_block_ok = True
        blocks_ok = 0
        for block_index in range(8):
            runtime_block = {
                key[len(f"transformer_1d_blocks.{block_index}."):]: shape
                for key, shape in runtime_state.items()
                if key.startswith(f"transformer_1d_blocks.{block_index}.")
            }
            gguf_block = {}
            marker = f"{prefix}.transformer_1d_blocks.{block_index}."
            for name, tensor in tensor_map.items():
                if name.startswith(marker):
                    gguf_block[name[len(marker):]] = [int(v) for v in tensor.shape]

            missing_runtime = sorted(set(gguf_block) - set(runtime_block))
            runtime_only = sorted(set(runtime_block) - set(gguf_block))
            shape_mismatches = []
            for key in sorted(set(gguf_block) & set(runtime_block)):
                expected = list(reversed(runtime_block[key])) if len(runtime_block[key]) == 2 else runtime_block[key]
                if gguf_block[key] != expected:
                    shape_mismatches.append({
                        "key": key,
                        "gguf_shape": gguf_block[key],
                        "runtime_expected_gguf_shape": expected,
                    })
            block_ok = (
                len(runtime_block) == 16
                and len(gguf_block) == 16
                and not missing_runtime
                and not runtime_only
                and not shape_mismatches
            )
            all_block_ok = all_block_ok and block_ok
            blocks_ok += int(block_ok)
            if not block_ok and len(block_reports) < 2:
                block_reports.append({
                    "block": block_index,
                    "missing_runtime_keys": missing_runtime[:4],
                    "runtime_only_keys": runtime_only[:4],
                    "shape_mismatches": shape_mismatches[:3],
                })

        runtime_register = runtime_state.get("learnable_registers")
        gguf_register = tensor_map.get(prefix + ".learnable_registers")
        register_expected = list(reversed(runtime_register)) if runtime_register else None
        register_actual = [int(v) for v in gguf_register.shape] if gguf_register is not None else None
        register_ok = register_actual == register_expected
        compatible = all_block_ok and register_ok

        connector_tensors = [
            tensor for name, tensor in tensor_map.items()
            if name.startswith(prefix + ".")
        ]
        storage_types = Counter(
            getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
            for tensor in connector_tensors
        )
        storage_bytes = sum(
            int(getattr(getattr(tensor, "data", None), "nbytes", 0))
            for tensor in connector_tensors
        )
        results[modality] = {
            "target": {"layers": 8, "heads": cfg["heads"], "head_dim": cfg["head_dim"], "width": cfg["width"]},
            "blocks_checked": 8,
            "blocks_ok": blocks_ok,
            "block_schema_ok": all_block_ok,
            "register_shape_ok": register_ok,
            "storage": {
                "tensor_count": len(connector_tensors),
                "quantization_types": dict(sorted(storage_types.items())),
                "mmap_bytes": storage_bytes,
            },
            **({"mismatch_examples": block_reports} if block_reports else {}),
            "compatible": compatible,
        }
        all_compatible = all_compatible and compatible

    return {
        "tensor_count": len(reader.tensors),
        "runtime_architecture_compatible": all_compatible,
        "modalities": results,
        "memory_mode": "PyTorch meta device; diagnostic gated layer only; no parameter storage allocated",
    }


@app.post("/api/test/gguf-runtime-compatibility")
def gguf_runtime_compatibility_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        report = _compare_gguf_runtime_compatibility(path)
        return jsonify({
            "test_id": "LTX23-GGUF-RUNTIME-COMPAT-001",
            "result": "PASS" if report["runtime_architecture_compatible"] else "INCOMPATIBLE",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("GGUF runtime compatibility test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-GGUF-RUNTIME-COMPAT-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500



def _validate_gguf_connector_weight_mapping(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    try:
        import importlib.util
        import torch
        from gguf import GGUFReader
    except ImportError as exc:
        raise RuntimeError(f"Required diagnostic dependency is unavailable: {exc.name}") from exc

    runtime_path = Path(__file__).parent / "beta_runtime" / "embeddings_connector.py"
    if not runtime_path.is_file():
        raise FileNotFoundError(f"Beta connector module not found: {runtime_path}")
    spec = importlib.util.spec_from_file_location("ltx23_weight_mapping_diagnostic", runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load beta connector module")
    runtime_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime_module)

    reader = GGUFReader(str(path), mode="r")
    gguf_tensors = {str(t.name): t for t in reader.tensors}
    configs = {
        "video": {"prefix": "video_embeddings_connector", "width": 4096, "heads": 32, "head_dim": 128},
        "audio": {"prefix": "audio_embeddings_connector", "width": 2048, "heads": 32, "head_dim": 64},
    }
    modality_results = {}
    all_ok = True

    for modality, cfg in configs.items():
        model = runtime_module.StandaloneEmbeddings1DConnector(
            attention_head_dim=cfg["head_dim"],
            num_attention_heads=cfg["heads"],
            num_layers=8,
            positional_embedding_max_pos=[4096],
            num_learnable_registers=128,
            apply_gated_attention=True,
            dtype=torch.float16,
            device=torch.device("meta"),
        )
        runtime_state = model.state_dict()
        prefix = cfg["prefix"]
        mapped = 0
        missing = []
        shape_mismatches = []
        for runtime_name, parameter in runtime_state.items():
            gguf_name = prefix + "." + runtime_name
            tensor = gguf_tensors.get(gguf_name)
            if tensor is None:
                missing.append(runtime_name)
                continue
            runtime_shape = [int(v) for v in parameter.shape]
            expected_gguf_shape = list(reversed(runtime_shape)) if len(runtime_shape) == 2 else runtime_shape
            actual_gguf_shape = [int(v) for v in tensor.shape]
            if actual_gguf_shape != expected_gguf_shape:
                shape_mismatches.append({
                    "key": runtime_name,
                    "expected_gguf_shape": expected_gguf_shape,
                    "actual_gguf_shape": actual_gguf_shape,
                })
            else:
                mapped += 1

        prefix_names = [name for name in gguf_tensors if name.startswith(prefix + ".")]
        expected_count = len(runtime_state)
        unexpected = max(0, len(prefix_names) - expected_count)
        modality_ok = (
            not missing and not shape_mismatches and unexpected == 0
            and len(prefix_names) == expected_count
        )
        modality_results[modality] = {
            "gguf_tensor_count": len(prefix_names),
            "runtime_parameter_count": expected_count,
            "mapped_shape_ok": mapped,
            "missing_runtime_parameters": len(missing),
            "unexpected_gguf_tensors": unexpected,
            "shape_mismatch_count": len(shape_mismatches),
            "mapping_ok": modality_ok,
            **({"missing_examples": missing[:3]} if missing else {}),
            **({"shape_mismatch_examples": shape_mismatches[:2]} if shape_mismatches else {}),
        }
        all_ok = all_ok and modality_ok
        del runtime_state, model

    return {
        "tensor_count": len(reader.tensors),
        "modalities": modality_results,
        "weight_mapping_ok": all_ok,
        "memory_mode": "PyTorch meta device; parameter storage not allocated; GGUF tensor payloads not loaded",
        "scope": "Exact runtime state-dict key mapping and GGUF shape-orientation validation; no dequantization or inference",
    }


@app.post("/api/test/gguf-connector-weight-mapping")
def gguf_connector_weight_mapping_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        report = _validate_gguf_connector_weight_mapping(path)
        return jsonify({
            "test_id": "LTX23-GGUF-CONNECTOR-WEIGHT-MAP-001",
            "result": "PASS" if report["weight_mapping_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("GGUF connector weight mapping failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-GGUF-CONNECTOR-WEIGHT-MAP-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500




def _dequantize_gguf_connector_payloads(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    try:
        import gc
        import numpy as np
        from gguf import GGUFReader, dequantize
    except ImportError as exc:
        raise RuntimeError(f"Required GGUF dequantization dependency is unavailable: {exc.name}") from exc

    reader = GGUFReader(str(path), mode="r")
    prefixes = {
        "video": "video_embeddings_connector.",
        "audio": "audio_embeddings_connector.",
    }
    tensors = {
        modality: [tensor for tensor in reader.tensors if str(tensor.name).startswith(prefix)]
        for modality, prefix in prefixes.items()
    }
    expected_per_modality = 129
    counts = {name: len(items) for name, items in tensors.items()}
    if any(count != expected_per_modality for count in counts.values()):
        raise ValueError(
            "Unexpected connector tensor inventory; expected 129 tensors per modality "
            f"(video={counts['video']}, audio={counts['audio']})"
        )

    max_output_bytes = 320 * 1024 * 1024
    quantization_types = Counter()
    dequantized_counts = {name: 0 for name in prefixes}
    max_output_bytes_seen = 0
    total = 0

    for modality, items in tensors.items():
        for tensor in items:
            element_count = int(tensor.n_elements)
            output_bytes = element_count * 4
            if output_bytes > max_output_bytes:
                raise MemoryError(
                    f"Tensor exceeds the 320 MiB per-tensor safety limit: "
                    f"{tensor.name} ({output_bytes // (1024 * 1024)} MiB)"
                )
            quant_type = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
            decoded = dequantize(tensor.data, tensor.tensor_type)
            if int(decoded.size) != element_count:
                raise ValueError(
                    f"Dequantized element count mismatch for {tensor.name}: "
                    f"{decoded.size} != {element_count}"
                )
            if not np.isfinite(decoded).all():
                raise ValueError(f"Non-finite values found in GGUF tensor {tensor.name}")
            quantization_types[quant_type] += 1
            dequantized_counts[modality] += 1
            max_output_bytes_seen = max(max_output_bytes_seen, int(decoded.nbytes))
            total += 1
            del decoded

    del tensors, reader
    gc.collect()
    return {
        "connector_tensor_count": sum(counts.values()),
        "dequantized_tensor_count": total,
        "modalities": {
            name: {
                "gguf_tensor_count": counts[name],
                "dequantized_ok": dequantized_counts[name],
                "all_payloads_ok": dequantized_counts[name] == counts[name],
            }
            for name in prefixes
        },
        "quantization_types": dict(sorted(quantization_types.items())),
        "max_dequantized_tensor_mib": round(max_output_bytes_seen / (1024 * 1024), 2),
        "per_tensor_output_limit_mib": 320,
        "memory_mode": "CPU-only; one tensor dequantized at a time; no model state-dict load or CUDA",
        "scope": "Actual GGUF connector payload access, quantized dequantization, element-count and finite-value validation",
        "payloads_ok": total == sum(counts.values()),
    }


@app.post("/api/test/gguf-connector-payloads")
def gguf_connector_payload_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        report = _dequantize_gguf_connector_payloads(path)
        return jsonify({
            "test_id": "LTX23-GGUF-CONNECTOR-PAYLOAD-001",
            "result": "PASS" if report["payloads_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("GGUF connector payload validation failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-GGUF-CONNECTOR-PAYLOAD-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500




def _test_beta_connector_weight_loading(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    try:
        import gc
        import numpy as np
        import torch
        from gguf import GGUFReader, dequantize
        import importlib.util
    except ImportError as exc:
        raise RuntimeError(f"Required beta loading dependency is unavailable: {exc.name}") from exc

    runtime_path = Path(__file__).parent / "beta_runtime" / "embeddings_connector.py"
    spec = importlib.util.spec_from_file_location("ltx23_beta_weight_load_diagnostic", runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load beta connector module")
    runtime_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime_module)

    reader = GGUFReader(str(path), mode="r")
    tensor_map = {str(t.name): t for t in reader.tensors}
    configs = {
        "video": {"prefix": "video_embeddings_connector", "width": 4096, "heads": 32, "head_dim": 128},
        "audio": {"prefix": "audio_embeddings_connector", "width": 2048, "heads": 32, "head_dim": 64},
    }
    max_tensor_bytes = 320 * 1024 * 1024
    modality_reports = {}
    total_loaded = 0
    quantization_types = Counter()

    for modality, cfg in configs.items():
        prefix = cfg["prefix"]
        loaded = 0
        blocks_ok = 0
        block_failures = []
        for block_index in range(8):
            block = runtime_module._TransformerBlock1D(
                cfg["width"], cfg["heads"], cfg["head_dim"],
                apply_gated_attention=True, dtype=torch.float16, device=torch.device("cpu"),
            )
            state = block.state_dict()
            block_ok = True
            for runtime_name, parameter in state.items():
                gguf_name = f"{prefix}.transformer_1d_blocks.{block_index}.{runtime_name}"
                tensor = tensor_map.get(gguf_name)
                if tensor is None:
                    block_ok = False
                    if len(block_failures) < 2:
                        block_failures.append({"block": block_index, "issue": "missing tensor"})
                    continue
                elements = int(tensor.n_elements)
                output_bytes = elements * 4
                if output_bytes > max_tensor_bytes:
                    raise MemoryError(f"Tensor exceeds 320 MiB safety limit: {gguf_name}")
                expected_shape = tuple(reversed([int(v) for v in tensor.shape])) if len(parameter.shape) == 2 else tuple(int(v) for v in tensor.shape)
                if tuple(parameter.shape) != expected_shape:
                    block_ok = False
                    if len(block_failures) < 2:
                        block_failures.append({"block": block_index, "issue": "shape mismatch"})
                    continue
                decoded = dequantize(tensor.data, tensor.tensor_type)
                if int(decoded.size) != elements or not np.isfinite(decoded).all():
                    del decoded
                    block_ok = False
                    if len(block_failures) < 2:
                        block_failures.append({"block": block_index, "issue": "invalid payload"})
                    continue
                source = np.asarray(decoded).reshape(expected_shape)
                source_tensor = torch.from_numpy(source.copy()).to(dtype=parameter.dtype)
                with torch.no_grad():
                    parameter.copy_(source_tensor)
                if not torch.isfinite(parameter).all().item():
                    block_ok = False
                    if len(block_failures) < 2:
                        block_failures.append({"block": block_index, "issue": "loaded parameter is non-finite"})
                quantization_types[getattr(tensor.tensor_type, "name", str(tensor.tensor_type))] += 1
                loaded += 1
                del source_tensor, source, decoded
            if block_ok and loaded >= (block_index + 1) * 16:
                blocks_ok += 1
            del state, block
            gc.collect()

        register_name = f"{prefix}.learnable_registers"
        register = tensor_map.get(register_name)
        register_ok = False
        if register is not None:
            register_shape = (128, cfg["width"])
            if tuple(reversed([int(v) for v in register.shape])) == register_shape:
                decoded = dequantize(register.data, register.tensor_type)
                if int(decoded.size) == 128 * cfg["width"] and np.isfinite(decoded).all():
                    values = torch.from_numpy(np.asarray(decoded).reshape(register_shape).copy()).to(torch.float16)
                    register_ok = bool(torch.isfinite(values).all().item())
                    quantization_types[getattr(register.tensor_type, "name", str(register.tensor_type))] += 1
                    loaded += 1
                    del values, decoded
                else:
                    del decoded
        modality_ok = blocks_ok == 8 and register_ok and loaded == 129
        modality_reports[modality] = {
            "blocks_loaded_ok": blocks_ok,
            "blocks_expected": 8,
            "parameters_loaded": loaded,
            "parameters_expected": 129,
            "register_loaded_ok": register_ok,
            "loading_ok": modality_ok,
            **({"failure_examples": block_failures} if block_failures else {}),
        }
        total_loaded += loaded
        gc.collect()

    del tensor_map, reader
    gc.collect()
    all_ok = all(item["loading_ok"] for item in modality_reports.values())
    return {
        "modalities": modality_reports,
        "parameters_loaded": total_loaded,
        "parameters_expected": 258,
        "quantization_types": dict(sorted(quantization_types.items())),
        "memory_mode": "CPU FP16 beta runtime; one transformer block instantiated and loaded at a time; no CUDA",
        "scope": "Actual GGUF dequantization, orientation conversion, parameter copy, and finite-value validation for every beta connector parameter",
        "weight_loading_ok": all_ok and total_loaded == 258,
    }


@app.post("/api/test/gguf-connector-weight-load")
def gguf_connector_weight_load_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        report = _test_beta_connector_weight_loading(path)
        return jsonify({
            "test_id": "LTX23-BETA-CONNECTOR-WEIGHT-LOAD-001",
            "result": "PASS" if report["weight_loading_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta connector weight-loading test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-CONNECTOR-WEIGHT-LOAD-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500




def _test_beta_connector_forward(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    try:
        import gc
        import numpy as np
        import torch
        from gguf import GGUFReader, dequantize
        import importlib.util
    except ImportError as exc:
        raise RuntimeError(f"Required beta forward-test dependency is unavailable: {exc.name}") from exc

    runtime_path = Path(__file__).parent / "beta_runtime" / "embeddings_connector.py"
    spec = importlib.util.spec_from_file_location("ltx23_beta_connector_forward", runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load beta connector module")
    runtime_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime_module)

    reader = GGUFReader(str(path), mode="r")
    tensor_map = {str(t.name): t for t in reader.tensors}
    configs = {
        "video": {"prefix": "video_embeddings_connector", "width": 4096, "heads": 32, "head_dim": 128},
        "audio": {"prefix": "audio_embeddings_connector", "width": 2048, "heads": 32, "head_dim": 64},
    }
    modality_reports = {}
    quantization_types = Counter()
    sequence_length = 8

    for modality, cfg in configs.items():
        connector = runtime_module.StandaloneEmbeddings1DConnector(
            attention_head_dim=cfg["head_dim"],
            num_attention_heads=cfg["heads"],
            num_layers=1,
            positional_embedding_max_pos=(4096,),
            num_learnable_registers=0,
            apply_gated_attention=True,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        state = connector.transformer_1d_blocks[0].state_dict()
        loaded = 0
        for runtime_name, parameter in state.items():
            gguf_name = f"{cfg['prefix']}.transformer_1d_blocks.0.{runtime_name}"
            tensor = tensor_map.get(gguf_name)
            if tensor is None:
                raise KeyError(f"Missing block-0 tensor: {gguf_name}")
            elements = int(tensor.n_elements)
            if elements * 4 > 320 * 1024 * 1024:
                raise MemoryError(f"Tensor exceeds 320 MiB safety limit: {gguf_name}")
            expected_shape = tuple(reversed([int(v) for v in tensor.shape])) if len(parameter.shape) == 2 else tuple(int(v) for v in tensor.shape)
            if tuple(parameter.shape) != expected_shape:
                raise ValueError(f"Shape mismatch for {gguf_name}: {tuple(parameter.shape)} != {expected_shape}")
            decoded = dequantize(tensor.data, tensor.tensor_type)
            if int(decoded.size) != elements or not np.isfinite(decoded).all():
                raise ValueError(f"Invalid decoded payload: {gguf_name}")
            source = np.asarray(decoded).reshape(expected_shape).copy()
            source_tensor = torch.from_numpy(source).to(dtype=parameter.dtype)
            with torch.no_grad():
                parameter.copy_(source_tensor)
            if not torch.isfinite(parameter).all().item():
                raise ValueError(f"Non-finite loaded parameter: {gguf_name}")
            quantization_types[getattr(tensor.tensor_type, "name", str(tensor.tensor_type))] += 1
            loaded += 1
            del source_tensor, source, decoded

        generator = torch.Generator(device="cpu").manual_seed(2304)
        hidden = torch.randn(
            (1, sequence_length, cfg["width"]),
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        with torch.inference_mode():
            output, _ = connector(hidden)
        expected_output_shape = (1, sequence_length, cfg["width"])
        output_ok = (
            tuple(output.shape) == expected_output_shape
            and bool(torch.isfinite(output).all().item())
        )
        modality_reports[modality] = {
            "block_index": 0,
            "parameters_loaded": loaded,
            "parameters_expected": len(state),
            "input_shape": list(hidden.shape),
            "output_shape": list(output.shape),
            "output_finite": bool(torch.isfinite(output).all().item()),
            "forward_ok": output_ok and loaded == len(state),
        }
        del output, hidden, state, connector
        gc.collect()

    del tensor_map, reader
    gc.collect()
    all_ok = all(item["forward_ok"] for item in modality_reports.values())
    return {
        "modalities": modality_reports,
        "sequence_length": sequence_length,
        "quantization_types": dict(sorted(quantization_types.items())),
        "memory_mode": "CPU FP32 beta runtime; one actual checkpoint transformer block per modality; 8-token input; no CUDA",
        "scope": "Load actual GGUF block-0 weights into beta runtime, execute attention/FFN/RoPE forward, validate output shape and finite values; registers and remaining 7 blocks are not executed in this smoke test",
        "forward_ok": all_ok,
    }


@app.post("/api/test/beta-connector-forward")
def beta_connector_forward_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        report = _test_beta_connector_forward(path)
        return jsonify({
            "test_id": "LTX23-BETA-CONNECTOR-FORWARD-001",
            "result": "PASS" if report["forward_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta connector forward test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-CONNECTOR-FORWARD-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


def _test_beta_connector_stack(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    try:
        import gc
        import numpy as np
        import torch
        from gguf import GGUFReader, dequantize
        import importlib.util
    except ImportError as exc:
        raise RuntimeError(f"Required beta stack-test dependency is unavailable: {exc.name}") from exc

    runtime_path = Path(__file__).parent / "beta_runtime" / "embeddings_connector.py"
    spec = importlib.util.spec_from_file_location("ltx23_beta_connector_stack", runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load beta connector module")
    runtime_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime_module)

    reader = GGUFReader(str(path), mode="r")
    tensor_map = {str(t.name): t for t in reader.tensors}
    configs = {
        "video": {"prefix": "video_embeddings_connector", "width": 4096, "heads": 32, "head_dim": 128},
        "audio": {"prefix": "audio_embeddings_connector", "width": 2048, "heads": 32, "head_dim": 64},
    }
    reports = {}
    quantization_types = Counter()
    sequence_length = 8
    layer_count = 8

    for modality, cfg in configs.items():
        connector = runtime_module.StandaloneEmbeddings1DConnector(
            attention_head_dim=cfg["head_dim"],
            num_attention_heads=cfg["heads"],
            num_layers=layer_count,
            positional_embedding_max_pos=(4096,),
            num_learnable_registers=0,
            apply_gated_attention=True,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        loaded = 0
        for block_index, block in enumerate(connector.transformer_1d_blocks):
            state = block.state_dict()
            for runtime_name, parameter in state.items():
                gguf_name = (
                    f"{cfg['prefix']}.transformer_1d_blocks."
                    f"{block_index}.{runtime_name}"
                )
                tensor = tensor_map.get(gguf_name)
                if tensor is None:
                    raise KeyError(f"Missing connector tensor: {gguf_name}")
                elements = int(tensor.n_elements)
                if elements * 4 > 320 * 1024 * 1024:
                    raise MemoryError(f"Tensor exceeds 320 MiB safety limit: {gguf_name}")
                expected_shape = (
                    tuple(reversed([int(v) for v in tensor.shape]))
                    if len(parameter.shape) == 2
                    else tuple(int(v) for v in tensor.shape)
                )
                if tuple(parameter.shape) != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for {gguf_name}: "
                        f"{tuple(parameter.shape)} != {expected_shape}"
                    )
                decoded = dequantize(tensor.data, tensor.tensor_type)
                if int(decoded.size) != elements or not np.isfinite(decoded).all():
                    raise ValueError(f"Invalid decoded payload: {gguf_name}")
                source = np.asarray(decoded).reshape(expected_shape).copy()
                source_tensor = torch.from_numpy(source).to(dtype=parameter.dtype)
                with torch.no_grad():
                    parameter.copy_(source_tensor)
                if not torch.isfinite(parameter).all().item():
                    raise ValueError(f"Non-finite loaded parameter: {gguf_name}")
                quantization_types[getattr(tensor.tensor_type, "name", str(tensor.tensor_type))] += 1
                loaded += 1
                del source_tensor, source, decoded
            del state
            gc.collect()

        generator = torch.Generator(device="cpu").manual_seed(2304)
        hidden = torch.randn(
            (1, sequence_length, cfg["width"]),
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        with torch.inference_mode():
            output, _ = connector(hidden)
        output_finite = bool(torch.isfinite(output).all().item())
        expected_shape = (1, sequence_length, cfg["width"])
        forward_ok = (
            tuple(output.shape) == expected_shape
            and output_finite
            and loaded == layer_count * 16
        )
        reports[modality] = {
            "blocks_loaded": layer_count,
            "blocks_expected": layer_count,
            "parameters_loaded": loaded,
            "parameters_expected": layer_count * 16,
            "input_shape": list(hidden.shape),
            "output_shape": list(output.shape),
            "output_finite": output_finite,
            "forward_ok": forward_ok,
        }
        del output, hidden, connector
        gc.collect()

    del tensor_map, reader
    gc.collect()
    all_ok = all(item["forward_ok"] for item in reports.values())
    return {
        "modalities": reports,
        "sequence_length": sequence_length,
        "quantization_types": dict(sorted(quantization_types.items())),
        "memory_mode": "CPU FP32 beta runtime; all 8 actual checkpoint blocks loaded per modality; 8-token input; no registers or CUDA",
        "scope": "Load and execute all eight real GGUF connector blocks sequentially for video and audio; validate every block parameter, output shape, and finite values. Register tokens are excluded from this bounded stack test.",
        "stack_forward_ok": all_ok,
    }


@app.post("/api/test/beta-connector-stack")
def beta_connector_stack_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        report = _test_beta_connector_stack(path)
        return jsonify({
            "test_id": "LTX23-BETA-CONNECTOR-STACK-001",
            "result": "PASS" if report["stack_forward_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta connector stack test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-CONNECTOR-STACK-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


def _test_beta_connector_registers(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")
    try:
        import gc
        import numpy as np
        import torch
        from gguf import GGUFReader, dequantize
        import importlib.util
    except ImportError as exc:
        raise RuntimeError(f"Required beta register-test dependency is unavailable: {exc.name}") from exc

    runtime_path = Path(__file__).parent / "beta_runtime" / "embeddings_connector.py"
    spec = importlib.util.spec_from_file_location("ltx23_beta_connector_registers", runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load beta connector module")
    runtime_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime_module)

    reader = GGUFReader(str(path), mode="r")
    tensor_map = {str(t.name): t for t in reader.tensors}
    configs = {
        "video": {"prefix": "video_embeddings_connector", "width": 4096, "heads": 32, "head_dim": 128},
        "audio": {"prefix": "audio_embeddings_connector", "width": 2048, "heads": 32, "head_dim": 64},
    }
    reports = {}
    quantization_types = Counter()
    input_length = 8
    expected_length = 1024

    for modality, cfg in configs.items():
        connector = runtime_module.StandaloneEmbeddings1DConnector(
            attention_head_dim=cfg["head_dim"],
            num_attention_heads=cfg["heads"],
            num_layers=0,
            positional_embedding_max_pos=(4096,),
            num_learnable_registers=128,
            apply_gated_attention=True,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        register = tensor_map.get(f"{cfg['prefix']}.learnable_registers")
        if register is None:
            raise KeyError(f"Missing register tensor for {modality}")
        expected_shape = (128, cfg["width"])
        actual_shape = tuple(reversed([int(v) for v in register.shape]))
        if actual_shape != expected_shape:
            raise ValueError(
                f"Register shape mismatch for {modality}: {actual_shape} != {expected_shape}"
            )
        elements = int(register.n_elements)
        if elements * 4 > 320 * 1024 * 1024:
            raise MemoryError(f"Register tensor exceeds 320 MiB safety limit: {modality}")
        decoded = dequantize(register.data, register.tensor_type)
        if int(decoded.size) != elements or not np.isfinite(decoded).all():
            raise ValueError(f"Invalid decoded register payload: {modality}")
        values = np.asarray(decoded).reshape(expected_shape).copy()
        parameter = connector.learnable_registers
        with torch.no_grad():
            parameter.copy_(torch.from_numpy(values).to(dtype=parameter.dtype))
        register_finite = bool(torch.isfinite(parameter).all().item())
        quantization_types[getattr(register.tensor_type, "name", str(register.tensor_type))] += 1

        generator = torch.Generator(device="cpu").manual_seed(2304)
        hidden = torch.randn(
            (1, input_length, cfg["width"]),
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )

        # Reference the actual ComfyUI/Lightricks register algorithm:
        # left-pad the prompt, mark valid prompt tokens in the additive mask,
        # extract valid tokens, pad the extracted sequence, flip the mask,
        # and replace padded positions with the tiled learned registers.
        official_padded = torch.nn.functional.pad(
            hidden, (0, 0, expected_length - input_length, 0), value=0.0
        )
        official_mask = torch.full(
            (1, 1, 1, expected_length), -10000.0, dtype=hidden.dtype
        )
        official_mask[..., -input_length:] = 0.0
        mask_binary = (
            official_mask.squeeze(1).squeeze(1).unsqueeze(-1) >= -9000.0
        ).int()
        non_zero_hidden = official_padded[:, mask_binary.squeeze().bool(), :]
        pad_length = expected_length - non_zero_hidden.shape[1]
        adjusted_hidden = torch.nn.functional.pad(
            non_zero_hidden, (0, 0, 0, pad_length), value=0.0
        )
        flipped_mask = torch.flip(mask_binary, dims=[1])
        tiled_registers = torch.tile(
            parameter, (expected_length // 128, 1)
        ).unsqueeze(0)
        reference_expanded = (
            flipped_mask * adjusted_hidden
            + (1 - flipped_mask) * tiled_registers
        )

        with torch.inference_mode():
            output, returned_mask = connector(hidden, official_mask)
            reference_output = torch.nn.functional.rms_norm(
                reference_expanded, (cfg["width"],), eps=1e-6
            )
        output_finite = bool(torch.isfinite(output).all().item())
        output_shape = tuple(output.shape)
        max_abs_diff = float((output - reference_output).abs().max().item())
        register_layout_parity = bool(torch.allclose(
            output, reference_output, rtol=1e-5, atol=1e-5
        ))
        returned_mask_ok = (
            returned_mask is not None
            and tuple(returned_mask.shape) == (1, 1, 1, expected_length)
            and bool(torch.count_nonzero(returned_mask).item() == 0)
        )
        reports[modality] = {
            "register_shape": list(parameter.shape),
            "register_finite": register_finite,
            "input_shape": list(hidden.shape),
            "output_shape": list(output_shape),
            "expected_output_tokens": expected_length,
            "output_finite": output_finite,
            "comfyui_register_layout_parity": register_layout_parity,
            "max_abs_diff_vs_comfyui": max_abs_diff,
            "attention_mask_zeroed": returned_mask_ok,
            "register_expansion_ok": (
                output_shape == (1, expected_length, cfg["width"])
                and register_finite
                and output_finite
                and register_layout_parity
                and returned_mask_ok
            ),
        }
        del output, hidden, parameter, values, decoded, connector
        gc.collect()

    del tensor_map, reader
    gc.collect()
    all_ok = all(item["register_expansion_ok"] for item in reports.values())
    return {
        "modalities": reports,
        "input_sequence_length": input_length,
        "expanded_sequence_length": expected_length,
        "quantization_types": dict(sorted(quantization_types.items())),
        "memory_mode": "CPU FP32 beta runtime; actual GGUF register tensors; zero transformer layers; exact ComfyUI/Lightricks register-layout reference comparison; no CUDA",
        "scope": "Load both actual GGUF register tensors and compare beta register expansion against the ComfyUI/Lightricks mask, padding, register replacement, and final RMS-normalization algorithm. Transformer attention/FFN is bypassed to isolate register-layout parity.",
        "register_expansion_ok": all_ok,
    }


@app.post("/api/test/beta-connector-registers")
def beta_connector_registers_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        report = _test_beta_connector_registers(path)
        return jsonify({
            "test_id": "LTX23-BETA-CONNECTOR-REGISTERS-001",
            "result": "PASS" if report["register_expansion_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta connector register test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-CONNECTOR-REGISTERS-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


def _test_beta_v2_projections(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"V2 projection checkpoint not found: {path}")
    try:
        import gc
        import math
        import torch
        import torch.nn.functional as F
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(f"Required V2 projection-test dependency is unavailable: {exc.name}") from exc

    torch.set_num_threads(min(2, torch.get_num_threads()))
    batch, tokens, embedding_dim, layer_count = 1, 2, 3840, 49
    generator = torch.Generator(device="cpu").manual_seed(2304)
    # Synthetic Gemma layer outputs keep this test independent of Gemma inference.
    hidden = torch.randn(
        (batch, tokens, embedding_dim, layer_count),
        generator=generator,
        dtype=torch.bfloat16,
        device="cpu",
    )
    attention_mask = torch.tensor([[1, 0]], dtype=torch.bool, device="cpu")
    variance = torch.mean(hidden ** 2, dim=2, keepdim=True)
    normalized = hidden * torch.rsqrt(variance + 1e-6)
    normalized = normalized.reshape(batch, tokens, embedding_dim * layer_count)
    normalized = torch.where(
        attention_mask.unsqueeze(-1), normalized, torch.zeros_like(normalized)
    )
    preprocessing_ok = (
        tuple(normalized.shape) == (batch, tokens, 188160)
        and bool(torch.isfinite(normalized).all().item())
        and bool(torch.count_nonzero(normalized[:, 1]).item() == 0)
    )
    if not preprocessing_ok:
        raise ValueError("V2 per-token RMS normalization/flatten/mask validation failed")

    modalities = {
        "video": {"width": 4096, "scale": math.sqrt(4096 / embedding_dim)},
        "audio": {"width": 2048, "scale": math.sqrt(2048 / embedding_dim)},
    }
    reports = {}
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        metadata = sf.metadata() or {}
        if metadata.get("model_version") != "2.3.0":
            raise ValueError("Projection checkpoint model_version is not 2.3.0")
        for modality, cfg in modalities.items():
            prefix = f"text_embedding_projection.{modality}_aggregate_embed"
            weight_key, bias_key = f"{prefix}.weight", f"{prefix}.bias"
            if weight_key not in sf.keys() or bias_key not in sf.keys():
                raise KeyError(f"Missing {modality} aggregate projection weight/bias")
            weight = sf.get_tensor(weight_key)
            bias = sf.get_tensor(bias_key)
            expected_weight = (cfg["width"], 188160)
            if tuple(weight.shape) != expected_weight or tuple(bias.shape) != (cfg["width"],):
                raise ValueError(f"{modality} projection tensor shape mismatch")
            if weight.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
                raise TypeError(f"{modality} projection tensors are not BF16")
            if not bool(torch.isfinite(weight).all().item()) or not bool(torch.isfinite(bias).all().item()):
                raise ValueError(f"{modality} projection contains non-finite parameters")
            projected_input = normalized * cfg["scale"]
            with torch.inference_mode():
                output = F.linear(projected_input, weight, bias)
            output_finite = bool(torch.isfinite(output).all().item())
            reports[modality] = {
                "weight_shape": list(weight.shape),
                "bias_shape": list(bias.shape),
                "dtype": "bfloat16",
                "input_shape": list(projected_input.shape),
                "output_shape": list(output.shape),
                "output_finite": output_finite,
                "projection_ok": (
                    tuple(output.shape) == (batch, tokens, cfg["width"])
                    and output_finite
                ),
            }
            del output, projected_input, weight, bias
            gc.collect()

    del normalized, hidden, variance
    gc.collect()
    all_ok = preprocessing_ok and all(item["projection_ok"] for item in reports.values())
    return {
        "modalities": reports,
        "gemma_hidden_shape": [batch, tokens, embedding_dim, layer_count],
        "normalized_shape": [batch, tokens, 188160],
        "preprocessing_ok": preprocessing_ok,
        "memory_mode": "CPU BF16; synthetic 49-layer hidden states; actual checkpoint projection weights; video/audio weights loaded and released sequentially; no CUDA",
        "scope": "Validate V2 per-token RMS normalization, 49-layer flattening, padding mask, modality-specific sqrt(width/3840) scaling, and real BF16 video/audio aggregate projection forward passes. Gemma inference and connector transformers are excluded.",
        "projection_forward_ok": all_ok,
    }


@app.post("/api/test/beta-v2-projections")
def beta_v2_projection_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        path = Path(str(payload.get("connector_path", DEFAULT_CONNECTOR))).expanduser()
        report = _test_beta_v2_projections(path)
        return jsonify({
            "test_id": "LTX23-BETA-V2-PROJECTIONS-001",
            "result": "PASS" if report["projection_forward_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta V2 projection test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-V2-PROJECTIONS-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


def _test_beta_conditioning_pipeline(projection_path: Path, gguf_path: Path, gemma_path: Path | None = None, include_registers: bool = False) -> dict:
    if not projection_path.is_file():
        raise FileNotFoundError(f"V2 projection checkpoint not found: {projection_path}")
    if not gguf_path.is_file():
        raise FileNotFoundError(f"Distilled GGUF not found: {gguf_path}")
    try:
        import gc
        import math
        import numpy as np
        import torch
        import torch.nn.functional as F
        from safetensors import safe_open
        from gguf import GGUFReader, dequantize
        import importlib.util
        import ctypes
        from llama_cpp import Llama, llama_cpp as binding
    except ImportError as exc:
        raise RuntimeError(f"Required beta pipeline dependency is unavailable: {exc.name}") from exc

    torch.set_num_threads(min(2, torch.get_num_threads()))
    runtime_path = Path(__file__).parent / "beta_runtime" / "embeddings_connector.py"
    spec = importlib.util.spec_from_file_location("ltx23_beta_conditioning_pipeline", runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load beta connector runtime")
    runtime_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime_module)

    reader = GGUFReader(str(gguf_path), mode="r")
    tensor_map = {str(t.name): t for t in reader.tensors}
    configs = {
        "video": {"prefix": "video_embeddings_connector", "width": 4096, "heads": 32, "head_dim": 128},
        "audio": {"prefix": "audio_embeddings_connector", "width": 2048, "heads": 32, "head_dim": 64},
    }
    reports = {}
    quantization_types = Counter()
    embedding_dim, layers = 3840, 49
    llm = None
    if gemma_path is None:
        batch, tokens = 1, 2
        generator = torch.Generator(device="cpu").manual_seed(2304)
        hidden_layers = torch.randn((batch, tokens, embedding_dim, layers), generator=generator, dtype=torch.bfloat16, device="cpu")
        variance = torch.mean(hidden_layers ** 2, dim=2, keepdim=True)
        features = (hidden_layers * torch.rsqrt(variance + 1e-6)).reshape(batch, tokens, 188160)
        del hidden_layers, variance
        feature_source = "synthetic"
    else:
        try:
            if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
                raise RuntimeError("Installed llama_cpp is missing llama_get_gemma3_layer_outputs")
            if not gemma_path.is_file():
                raise FileNotFoundError(f"Gemma GGUF not found: {gemma_path}")
            llm = Llama(model_path=str(gemma_path), n_gpu_layers=15, n_ctx=256, n_batch=64, logits_all=True, use_mmap=True, verbose=False)
            prompt_tokens = llm.tokenize(b"A red boat crossing a calm lake.", add_bos=True)
            if not prompt_tokens:
                raise RuntimeError("Gemma tokenizer returned no tokens")
            llm.reset()
            llm.eval(prompt_tokens)
            n_layers, n_tokens, n_embd = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
            ptr = binding.llama_get_gemma3_layer_outputs(llm._ctx.ctx, ctypes.byref(n_layers), ctypes.byref(n_tokens), ctypes.byref(n_embd))
            actual = (n_layers.value, n_tokens.value, n_embd.value)
            if not ptr or actual != (49, len(prompt_tokens), 3840):
                raise ValueError(f"Gemma native capture invalid: shape={actual}, tokens={len(prompt_tokens)}")
            raw = np.ctypeslib.as_array(ptr, shape=(n_layers.value*n_tokens.value*n_embd.value,))
            states = raw.reshape(n_tokens.value, n_layers.value, n_embd.value).copy()
            if not np.isfinite(states).all():
                raise ValueError("Gemma capture contains non-finite values")
            native_states = torch.from_numpy(states).to(dtype=torch.bfloat16)
            # Official LTX V2 input layout is [B,T,D,L], not [B,T,L,D].
            hidden = native_states.permute(0, 2, 1).unsqueeze(0).contiguous()
            variance = torch.mean(hidden ** 2, dim=2, keepdim=True)
            features = (hidden * torch.rsqrt(variance + 1e-6)).reshape(1, n_tokens.value, 188160)
            batch, tokens = 1, n_tokens.value
            del native_states, hidden, variance
            del raw, states
            feature_source = "actual_gemma"
        finally:
            if llm is not None:
                llm.close()
                llm = None
    gc.collect()

    with safe_open(str(projection_path), framework="pt", device="cpu") as sf:
        if (sf.metadata() or {}).get("model_version") != "2.3.0":
            raise ValueError("Projection checkpoint model_version is not 2.3.0")
        for modality, cfg in configs.items():
            projection_prefix = f"text_embedding_projection.{modality}_aggregate_embed"
            weight = sf.get_tensor(projection_prefix + ".weight")
            bias = sf.get_tensor(projection_prefix + ".bias")
            expected_projection_shape = (cfg["width"], 188160)
            if tuple(weight.shape) != expected_projection_shape or tuple(bias.shape) != (cfg["width"],):
                raise ValueError(f"{modality} projection shape mismatch")
            if weight.dtype != torch.bfloat16 or bias.dtype != torch.bfloat16:
                raise TypeError(f"{modality} projection is not BF16")
            projected_input = features * math.sqrt(cfg["width"] / embedding_dim)
            with torch.inference_mode():
                projected = F.linear(projected_input, weight, bias)
            projection_ok = (
                tuple(projected.shape) == (batch, tokens, cfg["width"])
                and bool(torch.isfinite(projected).all().item())
            )
            del weight, bias, projected_input
            gc.collect()
            if not projection_ok:
                raise ValueError(f"{modality} aggregate projection output invalid")

            connector = runtime_module.StandaloneEmbeddings1DConnector(
                attention_head_dim=cfg["head_dim"],
                num_attention_heads=cfg["heads"],
                num_layers=8,
                positional_embedding_max_pos=(4096,),
                num_learnable_registers=128 if include_registers else 0,
                apply_gated_attention=True,
                dtype=torch.float32,
                device=torch.device("cpu"),
            )
            loaded = 0
            for block_index, block in enumerate(connector.transformer_1d_blocks):
                for runtime_name, parameter in block.state_dict().items():
                    gguf_name = f"{cfg['prefix']}.transformer_1d_blocks.{block_index}.{runtime_name}"
                    tensor = tensor_map.get(gguf_name)
                    if tensor is None:
                        raise KeyError(f"Missing GGUF connector tensor: {gguf_name}")
                    elements = int(tensor.n_elements)
                    if elements * 4 > 320 * 1024 * 1024:
                        raise MemoryError(f"GGUF tensor exceeds 320 MiB safety limit: {gguf_name}")
                    expected_shape = (
                        tuple(reversed([int(v) for v in tensor.shape]))
                        if parameter.ndim == 2
                        else tuple(int(v) for v in tensor.shape)
                    )
                    if tuple(parameter.shape) != expected_shape:
                        raise ValueError(f"GGUF shape mismatch: {gguf_name}")
                    decoded = dequantize(tensor.data, tensor.tensor_type)
                    if int(decoded.size) != elements or not np.isfinite(decoded).all():
                        raise ValueError(f"Invalid GGUF payload: {gguf_name}")
                    source = np.asarray(decoded).reshape(expected_shape).copy()
                    with torch.no_grad():
                        parameter.copy_(torch.from_numpy(source).to(dtype=parameter.dtype))
                    quantization_types[getattr(tensor.tensor_type, "name", str(tensor.tensor_type))] += 1
                    loaded += 1
                    del decoded, source
                gc.collect()

            register_loaded = False
            register_finite = True
            if include_registers:
                register_name = f"{cfg['prefix']}.learnable_registers"
                register_tensor = tensor_map.get(register_name)
                if register_tensor is None:
                    raise KeyError(f"Missing GGUF connector register tensor: {register_name}")
                register_shape = tuple(reversed([int(v) for v in register_tensor.shape]))
                if register_shape != (128, cfg["width"]):
                    raise ValueError(f"GGUF register shape mismatch: {register_name}")
                register_decoded = dequantize(register_tensor.data, register_tensor.tensor_type)
                if int(register_decoded.size) != 128 * cfg["width"] or not np.isfinite(register_decoded).all():
                    raise ValueError(f"Invalid GGUF register payload: {register_name}")
                register_values = np.asarray(register_decoded).reshape(register_shape).copy()
                with torch.no_grad():
                    connector.learnable_registers.copy_(
                        torch.from_numpy(register_values).to(dtype=connector.learnable_registers.dtype)
                    )
                register_finite = bool(torch.isfinite(connector.learnable_registers).all().item())
                register_loaded = True
                quantization_types[getattr(register_tensor.tensor_type, "name", str(register_tensor.tensor_type))] += 1
                del register_decoded, register_values
                gc.collect()

            connector_input = projected.to(dtype=torch.float32)
            with torch.inference_mode():
                conditioned, returned_mask = connector(connector_input)
            expected_tokens = max(1024, tokens) if include_registers else tokens
            connector_ok = (
                loaded == 128
                and (register_loaded and register_finite if include_registers else True)
                and tuple(conditioned.shape) == (batch, expected_tokens, cfg["width"])
                and bool(torch.isfinite(conditioned).all().item())
                and (returned_mask is None)
            )
            reports[modality] = {
                "projection_output_shape": list(projected.shape),
                "connector_blocks_loaded": 8,
                "connector_parameters_loaded": loaded,
                "register_loaded": register_loaded,
                "register_finite": register_finite,
                "connector_input_shape": list(connector_input.shape),
                "conditioned_output_shape": list(conditioned.shape),
                "conditioned_output_finite": bool(torch.isfinite(conditioned).all().item()),
                "projection_finite": projection_ok,
                "pipeline_ok": connector_ok,
            }
            del projected, connector_input, conditioned, connector
            gc.collect()
            if not connector_ok:
                raise ValueError(f"{modality} connector pipeline output invalid")

    del features, tensor_map, reader
    gc.collect()
    return {
        "modalities": reports,
        "gemma_hidden_shape": [batch, tokens, embedding_dim, layers],
        "feature_source": feature_source,
        "feature_shape": [batch, tokens, 188160],
        "quantization_types": dict(sorted(quantization_types.items())),
        "memory_mode": "CPU BF16 aggregate projection; CPU FP32 beta connector; actual V2 projection safetensors and actual GGUF connector tensors; modalities sequential; no CUDA",
        "register_expansion_enabled": include_registers,
        "scope": "Use actual Gemma 49-layer capture when a Gemma path is supplied, then execute actual V2 modality projections and all eight actual GGUF connector blocks. When enabled, load each actual 128-register GGUF tensor and run the connector at its 1024-token expanded length. The default route retains synthetic input and excludes register expansion.",
        "pipeline_ok": all(item["pipeline_ok"] for item in reports.values()),
    }


@app.post("/api/test/beta-real-conditioning-pipeline")
def beta_real_conditioning_pipeline_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        gemma_value = str(payload.get("gemma_path", DEFAULT_GEMMA)).strip()
        if not gemma_value:
            raise ValueError("Gemma GGUF path is required")
        projection_path = Path(str(payload.get("connector_path", DEFAULT_CONNECTOR))).expanduser()
        gguf_path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        report = _test_beta_conditioning_pipeline(projection_path, gguf_path, Path(gemma_value).expanduser())
        return jsonify({
            "test_id": "LTX23-BETA-REAL-CONDITIONING-PIPELINE-001",
            "result": "PASS" if report["pipeline_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta real conditioning pipeline failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-REAL-CONDITIONING-PIPELINE-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


@app.post("/api/test/beta-real-conditioning-registers")
def beta_real_conditioning_registers_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        gemma_value = str(payload.get("gemma_path", DEFAULT_GEMMA)).strip()
        if not gemma_value:
            raise ValueError("Gemma GGUF path is required")
        projection_path = Path(str(payload.get("connector_path", DEFAULT_CONNECTOR))).expanduser()
        gguf_path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        report = _test_beta_conditioning_pipeline(
            projection_path, gguf_path, Path(gemma_value).expanduser(), include_registers=True
        )
        return jsonify({
            "test_id": "LTX23-BETA-REAL-CONDITIONING-REGISTERS-001",
            "result": "PASS" if report["pipeline_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta real conditioning with registers failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-REAL-CONDITIONING-REGISTERS-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


@app.post("/api/test/beta-conditioning-pipeline")
def beta_conditioning_pipeline_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        projection_path = Path(str(payload.get("connector_path", DEFAULT_CONNECTOR))).expanduser()
        gguf_path = Path(str(payload.get("gguf_path", DEFAULT_GGUF))).expanduser()
        report = _test_beta_conditioning_pipeline(projection_path, gguf_path)
        return jsonify({
            "test_id": "LTX23-BETA-CONDITIONING-PIPELINE-001",
            "result": "PASS" if report["pipeline_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta conditioning pipeline failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-CONDITIONING-PIPELINE-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500



def _test_beta_gemma_v2_capture(model_path: Path) -> dict:
    if not model_path.is_file():
        raise FileNotFoundError(f"Gemma GGUF not found: {model_path}")
    try:
        import ctypes
        import gc
        import numpy as np
        import torch
        import torch.nn.functional as F
        from llama_cpp import Llama, llama_cpp as binding
    except ImportError as exc:
        raise RuntimeError(f"Gemma capture dependency unavailable: {exc.name}") from exc

    if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
        raise RuntimeError("Installed llama_cpp is missing llama_get_gemma3_layer_outputs")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    prompt = "A red boat crossing a calm lake."
    llm = None
    try:
        llm = Llama(
            model_path=str(model_path),
            n_gpu_layers=15,
            n_ctx=256,
            n_batch=64,
            logits_all=True,
            use_mmap=True,
            verbose=False,
        )
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
        if not tokens:
            raise RuntimeError("Gemma tokenizer returned no tokens")
        llm.reset()
        llm.eval(tokens)
        n_layers, n_tokens, n_embd = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
        ptr = binding.llama_get_gemma3_layer_outputs(
            llm._ctx.ctx,
            ctypes.byref(n_layers),
            ctypes.byref(n_tokens),
            ctypes.byref(n_embd),
        )
        actual = (n_layers.value, n_tokens.value, n_embd.value)
        expected = (49, len(tokens), 3840)
        if not ptr:
            raise RuntimeError("Native Gemma layer capture returned NULL")
        if actual != expected:
            raise ValueError(f"Gemma capture shape {actual}; expected {expected}")
        count = n_layers.value * n_tokens.value * n_embd.value
        captured = np.ctypeslib.as_array(ptr, shape=(count,))
        states_np = captured.reshape(n_tokens.value, n_layers.value, n_embd.value).copy()
        del captured
        if not np.isfinite(states_np).all():
            raise ValueError("Gemma hidden states contain NaN or Inf")
        native_states = torch.from_numpy(states_np).to(dtype=torch.bfloat16)
        # Native [T,L,D] must be reordered to the official V2 [B,T,D,L].
        # Normalize over D=3840, then flatten D followed by L.
        hidden = native_states.permute(0, 2, 1).unsqueeze(0).contiguous()
        variance = torch.mean(hidden ** 2, dim=2, keepdim=True)
        normalized = hidden * torch.rsqrt(variance + 1e-6)
        features = normalized.reshape(1, n_tokens.value, 188160)
        # Independent reference: normalize each captured layer, stack layers
        # on the final axis, and flatten [D,L] in the official projection order.
        reference_layers = []
        for layer_index in range(n_layers.value):
            layer = native_states[:, layer_index, :]
            layer_variance = torch.mean(layer ** 2, dim=-1, keepdim=True)
            reference_layers.append(layer * torch.rsqrt(layer_variance + 1e-6))
        reference = torch.stack(reference_layers, dim=-1).reshape(1, n_tokens.value, 188160)
        layout_parity_ok = bool(torch.allclose(features, reference, rtol=1e-2, atol=4e-2))
        feature_ok = (
            tuple(features.shape) == (1, len(tokens), 188160)
            and bool(torch.isfinite(features).all().item())
            and layout_parity_ok
        )
        report = {
            "prompt_tokens": len(tokens),
            "captured_layers": n_layers.value,
            "hidden_width": n_embd.value,
            "native_capture_shape": list(actual),
            "v2_feature_shape": list(features.shape),
            "capture_finite": True,
            "v2_feature_finite": bool(torch.isfinite(features).all().item()),
            "v2_feature_preparation_ok": feature_ok,
            "v2_input_layout": "[B,T,3840,49]",
            "v2_flatten_order": "hidden_dimension_then_layer",
            "v2_layout_reference_match": layout_parity_ok,
            "memory_mode": "Actual Gemma GGUF inference; 15 GPU layers; mmap; CPU BF16 V2 feature preparation; no projection/connector weights loaded",
            "scope": "Run a short real Gemma prompt, capture all 49 native hidden layers, and validate per-layer/token RMS normalization and 188160-wide V2 feature assembly. Aggregate projections and connector stacks are intentionally excluded.",
        }
        del features, normalized, variance, hidden, native_states, reference_layers, reference, states_np
        gc.collect()
        if not feature_ok:
            raise ValueError("V2 feature preparation returned invalid shape or values")
        return report
    finally:
        if llm is not None:
            llm.close()
            del llm
        gc.collect()


@app.post("/api/test/beta-gemma-v2-capture")
def beta_gemma_v2_capture_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        model_value = str(payload.get("gemma_path", "")).strip()
        if not model_value:
            raise ValueError("Enter the local Gemma GGUF path")
        model_path = Path(model_value).expanduser()
        report = _test_beta_gemma_v2_capture(model_path)
        return jsonify({
            "test_id": "LTX23-BETA-GEMMA-V2-CAPTURE-001",
            "result": "PASS" if report["v2_feature_preparation_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta Gemma V2 capture test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-GEMMA-V2-CAPTURE-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


def _test_beta_vae_schema(video_path: Path, audio_path: Path) -> dict:
    import gc
    import json
    import torch
    from safetensors import safe_open
    from standalone_video_vae.causal_video_autoencoder import VideoVAE
    from standalone_audio_vae.audio_vae import AudioVAE

    results = {}
    paths = {"video": video_path, "audio": audio_path}
    for modality, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{modality} VAE checkpoint not found: {path}")

    with safe_open(str(video_path), framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        raw_config = metadata.get("config")
        if not raw_config:
            raise ValueError("Video VAE checkpoint is missing config metadata")
        root = json.loads(raw_config)
        config = root.get("vae", root)
        with torch.device("meta"):
            model = VideoVAE(version=2, config=config)
        model_state = model.state_dict()
        checkpoint_keys = set(checkpoint.keys())
        legacy = {
            "per_channel_statistics.channel",
            "per_channel_statistics.mean-of-stds",
            "per_channel_statistics.mean-of-stds_over_std-of-means",
        }
        active_checkpoint_keys = checkpoint_keys - legacy
        model_keys = set(model_state)
        missing = model_keys - active_checkpoint_keys
        unexpected = active_checkpoint_keys - model_keys
        mismatches = [
            key for key in model_keys & active_checkpoint_keys
            if tuple(model_state[key].shape) != tuple(checkpoint.get_slice(key).get_shape())
        ]
        results["video"] = {
            "checkpoint_tensor_count": len(checkpoint_keys),
            "model_tensor_count": len(model_keys),
            "legacy_statistics_count": len(checkpoint_keys & legacy),
            "missing_count": len(missing),
            "unexpected_count": len(unexpected),
            "shape_mismatch_count": len(mismatches),
            "config_class": config.get("_class_name"),
            "latent_channels": int(config.get("latent_channels", 0)),
            "schema_ok": not (missing or unexpected or mismatches),
        }
        del model_state, model
    gc.collect()

    with safe_open(str(audio_path), framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        if not metadata.get("config"):
            raise ValueError("Audio VAE checkpoint is missing config metadata")
        with torch.device("meta"):
            model = AudioVAE(metadata)
        model_state = model.state_dict()
        mapped_checkpoint = {}
        for key in checkpoint.keys():
            if key.startswith("audio_vae."):
                mapped_checkpoint["autoencoder." + key[len("audio_vae."):]] = key
            elif key.startswith("vocoder."):
                mapped_checkpoint[key] = key
        model_keys = set(model_state)
        checkpoint_keys = set(mapped_checkpoint)
        missing = model_keys - checkpoint_keys
        unexpected = checkpoint_keys - model_keys
        mismatches = [
            key for key in model_keys & checkpoint_keys
            if tuple(model_state[key].shape) != tuple(checkpoint.get_slice(mapped_checkpoint[key]).get_shape())
        ]
        results["audio"] = {
            "checkpoint_tensor_count": len(checkpoint.keys()),
            "model_tensor_count": len(model_keys),
            "missing_count": len(missing),
            "unexpected_count": len(unexpected),
            "shape_mismatch_count": len(mismatches),
            "config_present": True,
            "schema_ok": not (missing or unexpected or mismatches),
        }
        del model_state, model
    gc.collect()
    return {
        "modalities": results,
        "schema_ok": all(item["schema_ok"] for item in results.values()),
        "memory_mode": "PyTorch meta device; safetensors headers only; no parameter storage allocated; no CUDA",
        "scope": "Compare the LTX-2.3 beta video and audio VAE checkpoint keys and tensor shapes against the standalone model graphs. Does not load payloads or run encode/decode.",
    }


@app.post("/api/test/beta-vae-schema")
def beta_vae_schema_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        video_path = Path(str(payload.get("video_vae_path", "")).strip()).expanduser()
        audio_path = Path(str(payload.get("audio_vae_path", "")).strip()).expanduser()
        if not str(video_path) or not str(audio_path):
            raise ValueError("Both beta VAE checkpoint paths are required")
        report = _test_beta_vae_schema(video_path, audio_path)
        return jsonify({
            "test_id": "LTX23-BETA-VAE-SCHEMA-001",
            "result": "PASS" if report["schema_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta VAE schema test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-VAE-SCHEMA-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


def _test_beta_vae_payloads(video_path: Path, audio_path: Path) -> dict:
    import gc
    import torch
    from safetensors import safe_open

    results = {}
    for modality, path in (("video", video_path), ("audio", audio_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{modality} VAE checkpoint not found: {path}")
        tensor_count = 0
        total_bytes = 0
        nonfinite_count = 0
        with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
            for key in checkpoint.keys():
                tensor = checkpoint.get_tensor(key)
                flat = tensor.reshape(-1)
                total_bytes += tensor.numel() * tensor.element_size()
                for offset in range(0, flat.numel(), 1_048_576):
                    chunk = flat[offset:offset + 1_048_576]
                    if not torch.isfinite(chunk).all().item():
                        nonfinite_count += 1
                tensor_count += 1
                del flat, tensor
        results[modality] = {
            "checkpoint_tensor_count": tensor_count,
            "payload_bytes_read": total_bytes,
            "nonfinite_chunks": nonfinite_count,
            "payload_ok": tensor_count > 0 and nonfinite_count == 0,
        }
        gc.collect()

    return {
        "modalities": results,
        "payload_ok": all(item["payload_ok"] for item in results.values()),
        "memory_mode": "Safetensors payloads read one tensor at a time on CPU; finite checks chunked; no model allocation; no CUDA",
        "scope": "Reads every video/audio VAE tensor payload and checks all values for NaN or infinity. Does not copy weights into model parameters or run encode/decode.",
    }


@app.post("/api/test/beta-vae-payloads")
def beta_vae_payload_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        video_path = Path(str(payload.get("video_vae_path", "")).strip()).expanduser()
        audio_path = Path(str(payload.get("audio_vae_path", "")).strip()).expanduser()
        if not str(video_path) or not str(audio_path):
            raise ValueError("Both beta VAE checkpoint paths are required")
        report = _test_beta_vae_payloads(video_path, audio_path)
        return jsonify({
            "test_id": "LTX23-BETA-VAE-PAYLOAD-001",
            "result": "PASS" if report["payload_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta VAE payload test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-VAE-PAYLOAD-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


def _test_beta_vae_weight_load(video_path: Path, audio_path: Path) -> dict:
    import gc
    import json
    import torch
    from safetensors import safe_open
    from standalone_video_vae.causal_video_autoencoder import VideoVAE
    from standalone_audio_vae.audio_vae import AudioVAE

    results = {}
    for modality, path in (("video", video_path), ("audio", audio_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{modality} VAE checkpoint not found: {path}")

        with safe_open(str(path), framework="pt", device="cpu") as checkpoint:
            metadata = checkpoint.metadata() or {}
            if modality == "video":
                raw_config = metadata.get("config")
                if not raw_config:
                    raise ValueError("Video VAE checkpoint is missing config metadata")
                root = json.loads(raw_config)
                config = root.get("vae", root)
                with torch.device("meta"):
                    model = VideoVAE(version=2, config=config)
                source_keys = {key: key for key in checkpoint.keys()}
            else:
                if not metadata.get("config"):
                    raise ValueError("Audio VAE checkpoint is missing config metadata")
                with torch.device("meta"):
                    model = AudioVAE(metadata)
                source_keys = {}
                for key in checkpoint.keys():
                    if key.startswith("audio_vae."):
                        source_keys["autoencoder." + key[len("audio_vae."):]] = key
                    elif key.startswith("vocoder."):
                        source_keys[key] = key

            expected = model.state_dict()
            if set(expected) != set(source_keys):
                raise ValueError(f"{modality} VAE state mapping changed after schema validation")
            state = {target: checkpoint.get_tensor(source) for target, source in source_keys.items()}
            incompatible = model.load_state_dict(state, strict=True, assign=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise ValueError(f"{modality} VAE strict load reported incompatible keys")

            loaded = model.state_dict()
            meta_count = sum(1 for tensor in loaded.values() if tensor.is_meta)
            non_cpu_count = sum(1 for tensor in loaded.values() if tensor.device.type != "cpu")
            tensor_count = len(loaded)
            del state, expected
            results[modality] = {
                "checkpoint_tensor_count": len(source_keys),
                "loaded_tensor_count": tensor_count,
                "meta_tensor_count": meta_count,
                "non_cpu_tensor_count": non_cpu_count,
                "weights_loaded": tensor_count == len(source_keys) and meta_count == 0 and non_cpu_count == 0,
            }
            del loaded, model
        gc.collect()

    return {
        "modalities": results,
        "weights_loaded": all(item["weights_loaded"] for item in results.values()),
        "memory_mode": "Actual safetensors tensors assigned to beta model graphs on CPU; one modality at a time; no CUDA",
        "scope": "Strictly loads every actual video/audio VAE checkpoint tensor into the matching beta model state dict. Does not run encode/decode.",
    }


@app.post("/api/test/beta-vae-load")
def beta_vae_weight_load_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        video_path = Path(str(payload.get("video_vae_path", "")).strip()).expanduser()
        audio_path = Path(str(payload.get("audio_vae_path", "")).strip()).expanduser()
        if not str(video_path) or not str(audio_path):
            raise ValueError("Both beta VAE checkpoint paths are required")
        report = _test_beta_vae_weight_load(video_path, audio_path)
        return jsonify({
            "test_id": "LTX23-BETA-VAE-WEIGHT-LOAD-001",
            "result": "PASS" if report["weights_loaded"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta VAE weight load test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-VAE-WEIGHT-LOAD-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500


def _test_beta_vae_roundtrip(video_path: Path, audio_path: Path) -> dict:
    import gc
    import torch
    from standalone_video_vae.runtime import StandaloneVideoVAE
    from standalone_audio_vae.runtime import StandaloneAudioVAE

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the beta VAE round-trip test; CPU fallback is disabled.")

    results = {}
    video = None
    try:
        video = StandaloneVideoVAE(str(video_path), allow_tiled_fallback=True)
        pixels = torch.zeros((1, 32, 32, 3), dtype=torch.float32)
        video_latents = video.encode(pixels)
        video_pixels = video.decode(video_latents)
        torch.cuda.synchronize()
        results["video"] = {
            "encode_shape": list(video_latents.shape),
            "decode_shape": list(video_pixels.shape),
            "encode_finite": bool(torch.isfinite(video_latents).all().item()),
            "decode_finite": bool(torch.isfinite(video_pixels).all().item()),
            "roundtrip_ok": bool(torch.isfinite(video_latents).all().item() and torch.isfinite(video_pixels).all().item() and video_pixels.ndim == 5 and video_pixels.shape[0] == 1 and video_pixels.shape[-1] == 3),
        }
    finally:
        if video is not None:
            video.close()
            del video
        gc.collect()
        torch.cuda.empty_cache()

    audio = None
    try:
        audio = StandaloneAudioVAE(str(audio_path), device="cuda")
        channels = int(audio.model.autoencoder.encoder.in_channels)
        waveform = torch.zeros((1, channels, 4096), dtype=torch.float32)
        audio_latents = audio.encode(waveform, sample_rate=audio.model.sample_rate)
        decoded_audio = audio.decode(audio_latents)
        torch.cuda.synchronize()
        results["audio"] = {
            "encode_shape": list(audio_latents.shape),
            "decode_shape": list(decoded_audio.shape),
            "encode_finite": bool(torch.isfinite(audio_latents).all().item()),
            "decode_finite": bool(torch.isfinite(decoded_audio).all().item()),
            "roundtrip_ok": bool(torch.isfinite(audio_latents).all().item() and torch.isfinite(decoded_audio).all().item() and decoded_audio.ndim == 3 and decoded_audio.shape[0] == 1),
        }
    finally:
        if audio is not None:
            audio.close()
            del audio
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "modalities": results,
        "roundtrip_ok": all(item["roundtrip_ok"] for item in results.values()),
        "memory_mode": "CUDA inference; tiny synthetic inputs; video and audio loaded and executed sequentially; no disk writes",
        "scope": "Runs one-frame 32x32 video and 4096-sample audio encode/decode smoke tests. Checks output shapes and finite values; does not save outputs.",
    }


@app.post("/api/test/beta-vae-roundtrip")
def beta_vae_roundtrip_test():
    started = time.perf_counter()
    try:
        payload = request.get_json(silent=True) or {}
        video_path = Path(str(payload.get("video_vae_path", "")).strip()).expanduser()
        audio_path = Path(str(payload.get("audio_vae_path", "")).strip()).expanduser()
        if not str(video_path) or not str(audio_path):
            raise ValueError("Both beta VAE checkpoint paths are required")
        report = _test_beta_vae_roundtrip(video_path, audio_path)
        return jsonify({
            "test_id": "LTX23-BETA-VAE-ROUNDTRIP-001",
            "result": "PASS" if report["roundtrip_ok"] else "FAIL",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta VAE round-trip test failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-VAE-ROUNDTRIP-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500




@app.post("/api/test/beta-cuda-conditioning")
def beta_cuda_conditioning_test():
    started = time.perf_counter()
    conditioning = None
    gc_module = None
    try:
        import gc
        import importlib.util
        import torch
        gc_module = gc

        payload = request.get_json(silent=True) or {}
        gemma_path = Path(str(payload.get("gemma_path", DEFAULT_GEMMA)).strip()).expanduser()
        projection_path = Path(str(payload.get("connector_path", DEFAULT_CONNECTOR)).strip()).expanduser()
        gguf_path = Path(str(payload.get("gguf_path", DEFAULT_GGUF)).strip()).expanduser()
        for label, model_path in (
            ("Gemma GGUF", gemma_path),
            ("V2 projection checkpoint", projection_path),
            ("LTX-2.3 GGUF", gguf_path),
        ):
            if not model_path.is_file():
                raise FileNotFoundError(f"{label} not found: {model_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is disabled.")

        runtime_path = Path(__file__).parent / "beta_runtime" / "conditioning_v23.py"
        spec = importlib.util.spec_from_file_location("ltx23_beta_cuda_conditioning_test", runtime_path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not load the isolated LTX-2.3 conditioning runtime")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        conditioning = module.encode_prompt_v23(
            prompt="A red boat crossing a calm lake.",
            gemma_path=str(gemma_path),
            projection_path=str(projection_path),
            gguf_path=str(gguf_path),
            gpu_layers=15,
        )
        torch.cuda.synchronize()

        if not isinstance(conditioning, list) or len(conditioning) != 1:
            raise RuntimeError("Conditioning did not return the expected single sampler entry")
        context, metadata = conditioning[0]
        mask = metadata.get("attention_mask") if isinstance(metadata, dict) else None
        expected_shape = (1, 1024, 6144)
        if tuple(context.shape) != expected_shape:
            raise RuntimeError(f"AV context shape {tuple(context.shape)}; expected {expected_shape}")
        if context.device.type != "cuda" or not bool(torch.isfinite(context).all().item()):
            raise RuntimeError("Combined AV context is not finite CUDA data")
        if mask is None or tuple(mask.shape) != (1, 1024) or mask.dtype != torch.bool:
            raise RuntimeError("Sampler attention mask shape or dtype is invalid")
        if mask.device != context.device or not bool(mask.all().item()):
            raise RuntimeError("Sampler attention mask is not all-valid CUDA data")

        report = {
            "conditioning_output_shape": list(context.shape),
            "attention_mask_shape": list(mask.shape),
            "attention_mask_dtype": str(mask.dtype),
            "context_dtype": str(context.dtype),
            "context_device": str(context.device),
            "context_finite": True,
            "attention_mask_valid": True,
            "aggregate_projection_execution": "CUDA chunked FP32",
            "connector_execution": "CUDA block-swapped; actual 8-block video and audio connectors",
            "register_expansion": "128 actual GGUF registers per modality; 1024 tokens",
            "peak_cuda_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
            "memory_mode": "Actual Gemma GGUF capture; actual V2 safetensors projections on CUDA; actual GGUF connectors and registers block-swapped to CUDA; no CPU inference fallback",
            "scope": "Runs the exact encode_prompt_v23 conditioning function and validates the combined CUDA AV context and attention mask handed to the sampler. No transformer sampling, VAE decode, or disk writes.",
        }
        del context, mask, metadata
        return jsonify({
            "test_id": "LTX23-BETA-CUDA-CONDITIONING-HANDOFF-001",
            "result": "PASS",
            **report,
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta CUDA conditioning handoff failed: %s: %s", type(exc).__name__, exc)
        return jsonify({
            "test_id": "LTX23-BETA-CUDA-CONDITIONING-HANDOFF-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500
    finally:
        if conditioning is not None:
            del conditioning
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        if gc_module is not None:
            gc_module.collect()


@app.get("/api/test/beta-cuda-sampler-progress")
def beta_cuda_sampler_progress():
    with BETA_SAMPLER_PROGRESS_LOCK:
        return jsonify(dict(BETA_SAMPLER_PROGRESS))


@app.post("/api/test/beta-cuda-sampler-smoke")
def beta_cuda_sampler_smoke_test():
    with BETA_SAMPLER_PROGRESS_LOCK:
        BETA_SAMPLER_PROGRESS.update({"running": True, "percent": 0.0, "stage": "Loading models and Gemma conditioning", "step": "", "block": "", "elapsed": "", "eta_seconds": None})
    """Run real Gemma conditioning and one complete 48-block CUDA denoising pass."""
    started = time.perf_counter()
    try:
        import gc
        import importlib
        import sys
        from types import ModuleType
        import torch

        payload = request.get_json(silent=True) or {}
        gemma_path = Path(str(payload.get("gemma_path", DEFAULT_GEMMA)).strip()).expanduser()
        projection_path = Path(str(payload.get("connector_path", DEFAULT_CONNECTOR)).strip()).expanduser()
        gguf_path = Path(str(payload.get("gguf_path", DEFAULT_GGUF)).strip()).expanduser()
        prompt = str(payload.get("prompt", "A red boat crossing a calm lake.")).strip()
        if not prompt:
            raise ValueError("Prompt cannot be empty.")
        for label, model_path in (
            ("Gemma GGUF", gemma_path),
            ("V2 projection checkpoint", projection_path),
            ("LTX-2.3 GGUF", gguf_path),
        ):
            if not model_path.is_file():
                raise FileNotFoundError(f"{label} not found: {model_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is disabled.")

        repo_root = Path(__file__).resolve().parents[1]
        package_name = "_ltx2_studio_core"
        if package_name not in sys.modules:
            package = ModuleType(package_name)
            package.__path__ = [str(repo_root)]
            package.__package__ = package_name
            sys.modules[package_name] = package

        gguf_module = importlib.import_module("_ltx2_studio_core.studio.beta_runtime.gguf_mmap_v23")
        runtime_module = importlib.import_module("_ltx2_studio_core.studio.standalone_runtime.runtime_model")
        conditioning_module = importlib.import_module("_ltx2_studio_core.studio.beta_runtime.conditioning_v23")
        sampler_module = importlib.import_module("_ltx2_studio_core.beta_sampler_v23")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        handle = gguf_module.LTX23GGUFHandle(str(gguf_path))
        runtime_model = runtime_module.LTX2RuntimeModel(trim_interval_blocks=15)
        native_runtime = runtime_module.LTX2NativeRuntime(
            runtime_model, handle, "LTX-2.3 beta diagnostic sampler"
        )
        schema = sampler_module.validate_checkpoint_schema(handle)
        with BETA_SAMPLER_PROGRESS_LOCK:
            BETA_SAMPLER_PROGRESS.update({"stage": "Running Gemma and V2 conditioning", "percent": 0.0})
        conditioning = conditioning_module.encode_prompt_v23(
            prompt=prompt,
            gemma_path=str(gemma_path),
            projection_path=str(projection_path),
            gguf_path=str(gguf_path),
            gpu_layers=15,
            gguf_reader=handle.reader,
        )
        del runtime_model
        gc.collect()
        torch.cuda.empty_cache()

        # Tiny valid AV latents keep this diagnostic bounded while executing all 48 blocks.
        video_template = {
            "samples": torch.zeros((1, 128, 1, 2, 2), dtype=torch.float32),
            "downscale_ratio_spacial": 32,
        }
        audio_template = {
            "samples": torch.zeros((1, 8, 1, 16), dtype=torch.float32),
            "type": "audio",
        }
        progress_events = []
        def progress(event):
            progress_events.append({"step": event.get("step"), "block": event.get("block"), "percent": event.get("percent")})
            with BETA_SAMPLER_PROGRESS_LOCK:
                BETA_SAMPLER_PROGRESS.update({"stage": "Transformer execution", "percent": float(event.get("percent", 0.0)), "step": event.get("step", ""), "block": event.get("block", ""), "elapsed": event.get("elapsed", ""), "eta_seconds": event.get("eta_seconds")})

        sampled_video, sampled_audio = sampler_module.sample_block_swap(
            native_model=native_runtime,
            positive=conditioning,
            video_template=video_template,
            audio_template=audio_template,
            frame_rate=24.0,
            seed=12345,
            causal_temporal_positioning=False,
            working_set_trim_interval=15,
            progress_callback=progress,
            steps=8,
        )
        torch.cuda.synchronize()
        video = sampled_video["samples"]
        audio = sampled_audio["samples"]
        if tuple(video.shape) != (1, 128, 1, 2, 2) or tuple(audio.shape) != (1, 8, 1, 16):
            raise RuntimeError(
                f"Sampler latent shape mismatch: video={tuple(video.shape)}, audio={tuple(audio.shape)}"
            )
        if not bool(torch.isfinite(video).all().item()) or not bool(torch.isfinite(audio).all().item()):
            raise RuntimeError("Sampler returned NaN or Inf latent values")
        if float(video.float().abs().max().item()) == 0 or float(audio.float().abs().max().item()) == 0:
            raise RuntimeError("Sampler returned an all-zero AV latent")
        if not any(item.get("block") == "48/48" for item in progress_events):
            raise RuntimeError("Sampler did not report completion of transformer block 48/48")

        with BETA_SAMPLER_PROGRESS_LOCK:
            BETA_SAMPLER_PROGRESS.update({"running": False, "percent": 100.0, "stage": "Completed", "step": "8/8", "block": "48/48", "elapsed": f"{time.perf_counter() - started:.1f}s", "eta_seconds": 0})
        return jsonify({
            "test_id": "LTX23-BETA-CUDA-8STEP-SAMPLER-001",
            "result": "PASS",
            "prompt": prompt,
            "transformer_blocks_validated": schema["blocks_ok"],
            "transformer_blocks_executed": 48,
            "denoising_steps": 8,
            "transformer_block_executions": 384,
            "sampler_progress_events": len(progress_events),
            "video_latent_shape": list(video.shape),
            "audio_latent_shape": list(audio.shape),
            "video_latent_finite": True,
            "audio_latent_finite": True,
            "video_latent_rms": round(float(video.float().square().mean().sqrt().item()), 6),
            "audio_latent_rms": round(float(audio.float().square().mean().sqrt().item()), 6),
            "peak_cuda_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
            "memory_mode": "Actual Gemma V2 conditioning; actual GGUF 48-block AV transformer; CUDA block-swapped weights; tiny synthetic latents; CPU fallback disabled",
            "scope": "Executes all 48 actual LTX-2.3 transformer blocks for the complete 8-step distilled schedule and performs eight Euler AV latent updates on tiny synthetic latents. Diagnostic sampler validation only; no VAE decode or output files.",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta CUDA 8-step sampler test failed: %s: %s", type(exc).__name__, exc)
        with BETA_SAMPLER_PROGRESS_LOCK:
            BETA_SAMPLER_PROGRESS.update({"running": False, "stage": "Failed", "error": f"{type(exc).__name__}: {exc}"})
        return jsonify({
            "test_id": "LTX23-BETA-CUDA-8STEP-SAMPLER-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500
    finally:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            import gc
            gc.collect()
        except Exception:
            pass


@app.post("/api/test/beta-full-av-decode")
def beta_full_av_decode_test():
    """Run the distilled 8-step AV sampler, then decode both outputs with beta VAEs."""
    started = time.perf_counter()
    progress_reset = {"running": True, "percent": 0.0, "stage": "Loading models and Gemma conditioning",
                      "step": "", "block": "", "elapsed": "", "eta_seconds": None}
    with BETA_SAMPLER_PROGRESS_LOCK:
        BETA_SAMPLER_PROGRESS.update(progress_reset)
    try:
        import gc
        import importlib
        import sys
        from types import ModuleType
        import torch

        payload = request.get_json(silent=True) or {}
        paths = {
            "Gemma GGUF": Path(str(payload.get("gemma_path", DEFAULT_GEMMA)).strip()).expanduser(),
            "V2 projection checkpoint": Path(str(payload.get("connector_path", DEFAULT_CONNECTOR)).strip()).expanduser(),
            "distilled LTX-2.3 GGUF": Path(str(payload.get("gguf_path", DEFAULT_GGUF)).strip()).expanduser(),
            "video VAE": Path(str(payload.get("video_vae_path", "")).strip()).expanduser(),
            "audio VAE": Path(str(payload.get("audio_vae_path", "")).strip()).expanduser(),
        }
        for label, path in paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"{label} not found: {path}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is disabled.")

        repo_root = Path(__file__).resolve().parents[1]
        package_name = "_ltx2_studio_core"
        if package_name not in sys.modules:
            package = ModuleType(package_name)
            package.__path__ = [str(repo_root)]
            package.__package__ = package_name
            sys.modules[package_name] = package

        gguf_module = importlib.import_module("_ltx2_studio_core.studio.beta_runtime.gguf_mmap_v23")
        runtime_module = importlib.import_module("_ltx2_studio_core.studio.standalone_runtime.runtime_model")
        conditioning_module = importlib.import_module("_ltx2_studio_core.studio.beta_runtime.conditioning_v23")
        sampler_module = importlib.import_module("_ltx2_studio_core.beta_sampler_v23")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        handle = gguf_module.LTX23GGUFHandle(str(paths["distilled LTX-2.3 GGUF"]))
        runtime_model = runtime_module.LTX2RuntimeModel(trim_interval_blocks=15)
        native_runtime = runtime_module.LTX2NativeRuntime(runtime_model, handle, "LTX-2.3 beta full AV decode diagnostic")
        schema = sampler_module.validate_checkpoint_schema(handle)
        if schema.get("blocks_ok") != 48:
            raise RuntimeError(f"Expected 48 validated transformer blocks, got {schema.get('blocks_ok')}")
        conditioning = conditioning_module.encode_prompt_v23(
            prompt="A red boat crossing a calm lake.",
            gemma_path=str(paths["Gemma GGUF"]),
            projection_path=str(paths["V2 projection checkpoint"]),
            gguf_path=str(paths["distilled LTX-2.3 GGUF"]),
            gpu_layers=15,
            gguf_reader=handle.reader,
        )
        del runtime_model
        gc.collect()
        torch.cuda.empty_cache()

        events = []
        def progress(event):
            events.append(event)
            with BETA_SAMPLER_PROGRESS_LOCK:
                BETA_SAMPLER_PROGRESS.update({
                    "stage": "Distilled AV transformer",
                    "percent": float(event.get("percent", 0.0)),
                    "step": event.get("step", ""),
                    "block": event.get("block", ""),
                    "elapsed": event.get("elapsed", ""),
                    "eta_seconds": event.get("eta_seconds"),
                })

        video_template = {"samples": torch.zeros((1, 128, 1, 2, 2), dtype=torch.float32),
                          "downscale_ratio_spacial": 32}
        audio_template = {"samples": torch.zeros((1, 8, 1, 16), dtype=torch.float32), "type": "audio"}
        sampled_video, sampled_audio = sampler_module.sample_block_swap(
            native_model=native_runtime, positive=conditioning,
            video_template=video_template, audio_template=audio_template,
            frame_rate=24.0, seed=12345, causal_temporal_positioning=False,
            working_set_trim_interval=15, progress_callback=progress, steps=8,
        )
        torch.cuda.synchronize()
        video_latents = sampled_video["samples"].detach()
        audio_latents = sampled_audio["samples"].detach()
        if not torch.isfinite(video_latents).all().item() or not torch.isfinite(audio_latents).all().item():
            raise RuntimeError("Sampler produced non-finite AV latents")
        if not any(item.get("block") == "48/48" for item in events):
            raise RuntimeError("Sampler did not complete all 48 transformer blocks")

        del sampled_video, sampled_audio, conditioning, native_runtime, handle
        gc.collect()
        torch.cuda.empty_cache()
        with BETA_SAMPLER_PROGRESS_LOCK:
            BETA_SAMPLER_PROGRESS.update({"stage": "Video VAE decode", "percent": 96.0, "step": "8/8", "block": "48/48"})

        from _ltx2_studio_core.studio.standalone_video_vae.runtime import StandaloneVideoVAE
        from _ltx2_studio_core.studio.standalone_audio_vae.runtime import StandaloneAudioVAE
        video_vae = None
        try:
            video_vae = StandaloneVideoVAE(str(paths["video VAE"]), allow_tiled_fallback=True)
            decoded_video = video_vae.decode(video_latents)
            torch.cuda.synchronize()
            video_result = {
                "latent_shape": list(video_latents.shape), "decoded_shape": list(decoded_video.shape),
                "decode_finite": bool(torch.isfinite(decoded_video).all().item()),
            }
            del decoded_video
        finally:
            if video_vae is not None:
                video_vae.close()
                del video_vae
            gc.collect()
            torch.cuda.empty_cache()

        with BETA_SAMPLER_PROGRESS_LOCK:
            BETA_SAMPLER_PROGRESS.update({"stage": "Audio VAE decode", "percent": 98.0})
        audio_vae = None
        try:
            audio_vae = StandaloneAudioVAE(str(paths["audio VAE"]), device="cuda")
            decoded_audio = audio_vae.decode(audio_latents)
            torch.cuda.synchronize()
            audio_result = {
                "latent_shape": list(audio_latents.shape), "decoded_shape": list(decoded_audio.shape),
                "decode_finite": bool(torch.isfinite(decoded_audio).all().item()),
                "sample_rate": audio_vae.output_sample_rate,
            }
            del decoded_audio
        finally:
            if audio_vae is not None:
                audio_vae.close()
                del audio_vae
            gc.collect()
            torch.cuda.empty_cache()

        passed = video_result["decode_finite"] and audio_result["decode_finite"]
        with BETA_SAMPLER_PROGRESS_LOCK:
            BETA_SAMPLER_PROGRESS.update({"running": False, "percent": 100.0, "stage": "Completed" if passed else "Failed",
                                          "step": "8/8", "block": "48/48", "elapsed": f"{time.perf_counter()-started:.1f}s",
                                          "eta_seconds": 0})
        return jsonify({
            "test_id": "LTX23-BETA-CUDA-8STEP-VAE-DECODE-001",
            "result": "PASS" if passed else "FAIL",
            "model_variant": "LTX-2.3 Distilled GGUF; 8-step schedule",
            "transformer_blocks_validated": schema["blocks_ok"],
            "transformer_block_executions": 384,
            "sampler_progress_events": len(events),
            "video": video_result,
            "audio": audio_result,
            "peak_cuda_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
            "memory_mode": "Actual Gemma V2 conditioning; actual 48-block CUDA AV transformer; sequential CUDA video/audio VAE decode; CPU fallback disabled",
            "scope": "End-to-end diagnostic from real prompt conditioning through eight distilled denoising steps and both VAE decoders, using tiny synthetic AV latents. No files are saved; not a visual/audio quality test.",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        })
    except Exception as exc:
        log.error("Beta full AV decode test failed: %s: %s", type(exc).__name__, exc)
        with BETA_SAMPLER_PROGRESS_LOCK:
            BETA_SAMPLER_PROGRESS.update({"running": False, "stage": "Failed", "error": f"{type(exc).__name__}: {exc}"})
        return jsonify({
            "test_id": "LTX23-BETA-CUDA-8STEP-VAE-DECODE-001",
            "result": "FAIL",
            "error": f"{type(exc).__name__}: {exc}",
            "total_seconds": round(time.perf_counter() - started, 3),
            "disk_writes": False,
            "production_files_modified": False,
        }), 500
    finally:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            import gc
            gc.collect()
        except Exception:
            pass


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=False, threaded=True)
