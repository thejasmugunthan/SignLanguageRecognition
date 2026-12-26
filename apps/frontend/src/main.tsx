import React, {useEffect, useRef, useState} from "react";
import {createRoot} from "react-dom/client";
import "./style.css";

type Sign = {id:string, word:string, demo?:boolean, confidence?:number};
type Analysis = {prediction:Sign|null, reason?:string, candidates?:Sign[], handVisibility?:number, threshold?:number};
type Trial = {target:string, prediction:string|null, ms:number|null};
const demo50 = location.port==="5182";
const expanded = location.port==="5181";
const contextual = demo50 || expanded || location.port==="5180";
const amrita = location.port==="5179";
const cameraModel = contextual || amrita || location.port==="5178";
const adapt = location.port==="5177";
const fullModel = location.port==="5176";
const mixed = location.port==="5175";
const pilot = cameraModel || mixed || location.port==="5174";
const api = "http://127.0.0.1:"+(demo50?"8018":expanded?"8017":contextual?"8016":amrita?"8015":cameraModel?"8014":adapt?"8013":fullModel?"8012":mixed?"8011":pilot?"8010":"8000");
const post = async (route:string, body:object) => {
  const response = await fetch(api + route, {method:"POST", headers:{"Content-Type":"application/json"},
    body:JSON.stringify(body), signal:AbortSignal.timeout(20000)});
  if (!response.ok) throw Error((await response.json()).detail || "Service unavailable");
  return response;
};

function App() {
  const [leftMode,setLeftMode] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);
  const preview = useRef("");
  const session = useRef(0);
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream|null>(null);
  const socket = useRef<WebSocket|null>(null);
  const finish = useRef(()=>{});
  const voice = useRef<HTMLAudioElement|null>(null);
  const [options, setOptions] = useState<Sign[]>([]);
  const [signs, setSigns] = useState<Sign[]>([]);
  const [sentence, setSentence] = useState("");
  const [status, setStatus] = useState("Start your camera or upload a video.");
  const [camera, setCamera] = useState(false);
  const [stage, setStage] = useState("idle");
  const [frames, setFrames] = useState(0);
  const [vocab, setVocab] = useState<Sign[]>([]);
  const [test, setTest] = useState(false);
  const [subset, setSubset] = useState(false);
  const [trials, setTrials] = useState<Trial[]>([]);
  const [automatic, setAutomatic] = useState(false);
  const [person,setPerson] = useState("1");
  const [model,setModel] = useState("");
  const [gate,setGate] = useState("");
  const [revision,refresh] = useState(0);
  useEffect(()=>{
    if (!pilot || !test) return;
    const controller = new AbortController();
    fetch(api+"/pilot/"+person,{signal:controller.signal}).then(r=>{
      if (!r.ok) throw Error("Cannot load pilot session");
      return r.json();
    }).then(data=>{
      if(controller.signal.aborted) return;
      setTrials(data.trials); setModel(data.model_id);
      const missing = data.gate.reasons.map((reason:string)=>{
        if(reason.startsWith("unseen: missing")) return "Fresh signer evaluation pending.";
        if(reason.startsWith("external: missing")) return "Independent video evaluation pending.";
        return reason;
      });
      setGate(demo50?"Demo scores only.":data.gate.passed?"Pilot passed":missing.join(" "));
    }).catch(e=>{if(!controller.signal.aborted) setGate(String(e))});
    return ()=>controller.abort();
  },[person,test,revision]);
  const busy = stage !== "idle";
  const list = (subset || cameraModel) ? vocab.filter(s=>s.demo) : vocab;
  const target = list[trials.length];
  const hits = trials.filter(t=>t.prediction===t.target).length;
  const missed = trials.filter(t=>!t.prediction).length;
  const demoCount = vocab.filter(s=>s.demo).length;

  function clearPreview() {
    if (!preview.current) return;
    URL.revokeObjectURL(preview.current);
    preview.current = "";
    if (video.current) {
      video.current.removeAttribute("src");
      video.current.controls = false;
      video.current.load();
    }
  }
  function release() {
    session.current++;
    clearPreview();
    const ws = socket.current;
    socket.current = null;
    ws?.close();
    stream.current?.getTracks().forEach(track=>track.stop());
    stream.current = null;
    if (video.current) video.current.srcObject = null;
    if (voice.current) {
      voice.current.pause();
      URL.revokeObjectURL(voice.current.src);
      voice.current = null;
    }
  }
  useEffect(()=>()=>release(),[]);
  useEffect(()=>{
    if(!cameraModel) return;
    const controller=new AbortController();
    fetch(api+"/vocabulary",{signal:controller.signal}).then(async r=>{
      if(!r.ok) throw Error("Vocabulary unavailable.");
      const loaded:Sign[]=await r.json();
      if(!controller.signal.aborted) setVocab(loaded.sort((a,b)=>a.id.localeCompare(b.id)));
    }).catch(e=>{if(!controller.signal.aborted) setStatus(String(e))});
    return ()=>controller.abort();
  },[]);
  function stop() {
    release(); setOptions([]);
    setCamera(false); setStage("idle"); setFrames(0);
    setSigns([]); setSentence(""); setStatus("Camera stopped.");
  }
  async function start() {
    clearPreview();
    setStage("starting");
    try {
      const response = await fetch(api+"/vocabulary", {signal:AbortSignal.timeout(6000)});
      if (!response.ok) throw Error("Model unavailable. Check the backend.");
      const loaded:Sign[] = await response.json();
      setVocab(loaded.sort((a,b)=>a.id.localeCompare(b.id)));
      const media = await navigator.mediaDevices.getUserMedia({video:true,audio:false});
      stream.current = media;
      if (!video.current) {release(); return;}
      video.current.srcObject = media;
      await video.current.play();
      media.getTracks().forEach(t=>t.onended=stop);
      setCamera(true); setStatus("Ready. Record one sign at a time.");
    } catch (e) {stop(); setStatus(String(e));}
    finally {setStage("idle");}
  }
  async function speak(text:string) {
    const attempt = session.current;
    setStage("speech");
    try {
      const audio = await (await post("/speech",{text})).blob();
      if (attempt !== session.current) return;
      if (voice.current) URL.revokeObjectURL(voice.current.src);
      const player = new Audio(URL.createObjectURL(audio));
      voice.current = player;
      player.onended = player.onerror = ()=>setStage("idle");
      await player.play();
    } catch(e) {setStatus(String(e)); setStage("idle");}
  }
  function acceptPrediction(result:Analysis) {
      const pred = result.prediction;
      setOptions([]);
      if (!pred) {
        const visibility = Math.round(100*(result.handVisibility??0));
        if (result.reason==="too_short") setStatus("Too few frames. Record one sign for at least a second.");
        else if (result.reason==="hands") setStatus("Hands detected in "+visibility+"% of frames. Keep your hands and shoulders visible.");
        else if(result.reason==="outside") setStatus("No matching demo sign. Check the supported words and try again.");
        else if(contextual){setStatus("Uncertain sign. Review the suggestions or try again.");if(!test)setOptions(result.candidates??[]);}
        else {
          setStatus("No confident match. Hands visible in "+visibility+"% of frames. Best score "+((result.candidates?.[0]?.confidence??0)*100).toFixed(1)+"% (need "+Math.round(100*(result.threshold??.7))+"%).");
          if (!test) setOptions(result.candidates??[]);
        }
        return;
      }
      setStatus(pred.word+" · "+Math.round((pred.confidence??0)*100)+"% model confidence");
      if (!test) {
        setSigns(old=>[...old,pred]); setSentence("");
        if (automatic) void speak(pred.word);
      }
  }
  async function upload(file:File) {
    setOptions([]);
    if (file.size===0 || file.size>100*1024*1024) {
      setStatus("Choose a nonempty video up to 100 MB."); return;
    }
    const attempt = session.current;
    if (!camera && video.current) {
      clearPreview();
      preview.current = URL.createObjectURL(file);
      video.current.src = preview.current;
      video.current.controls = true;
    }
    setStage("uploading"); setStatus("Recognizing "+file.name+"…");
    try {
      const response = await fetch(api+"/recognize/video"+(leftMode?"?left=1":""), {
        method:"POST",headers:{"Content-Type":"application/octet-stream"},
        body:file,signal:AbortSignal.timeout(90000)
      });
      const result = await response.json();
      if (attempt !== session.current) return;
      if (!response.ok) throw Error(result.detail || "Could not read the video.");
      setStage("idle");
      acceptPrediction(result);
    } catch(e) {
      if (attempt === session.current) {setStage("idle"); setStatus(String(e));}
    }
  }
  function record() {
    setOptions([]);
    const scored = pilot && test;
    const query = scored ? "?"+new URLSearchParams({participant:person,model,target:target.id}) : leftMode?"?left=1":"";
    const ws = new WebSocket(api.replace("http","ws")+"/ws/recognize"+query);
    let result:any;
    socket.current = ws;
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d")!;
    let interval = 0, ended = 0, pending = false;
    const current = ()=>socket.current === ws;
    const cleanup = ()=>{
      clearInterval(interval); clearTimeout(timeout);
      if (current()) {socket.current = null; ws.close(); setStage("idle");}
    };
    const fail = (message:string)=>{
      if (current()) {
        setStatus(message);
        if(scored){setModel("");refresh(n=>n+1);}
      }
      cleanup();
    };
    const timeout = window.setTimeout(()=>fail("Recording timed out. Try again."),45000);
    setStage("connecting"); setFrames(0); setStatus("Connecting…");
    finish.current = ()=>{
      if (!current() || ended || ws.readyState!==WebSocket.OPEN) return;
      ended = performance.now(); clearInterval(interval);
      setStage("predicting"); setStatus("Recognizing…");
      ws.send("finish");
    };
    ws.onopen = ()=>{
      if (!current()) return;
      setStage("recording"); setStatus("Signing • Finish when done");
      interval = window.setInterval(()=>{
        const v = video.current;
        if (!current() || !v || !v.videoWidth || pending || ended) return;
        const scale = Math.min(640/v.videoWidth,480/v.videoHeight);
        canvas.width = Math.round(v.videoWidth*scale);
        canvas.height = Math.round(v.videoHeight*scale);
        ctx.drawImage(v,0,0,canvas.width,canvas.height);
        pending = true;
        canvas.toBlob(blob=>{
          if (!current() || ended) return;
          if (blob && ws.readyState===WebSocket.OPEN) ws.send(blob);
          else fail("Camera frame unavailable.");
        },"image/jpeg",.9);
      },67);
    };
    ws.onmessage = event=>{
      if (!current()) return;
      const data = JSON.parse(event.data);
      if (data.error) return fail(data.error);
      if (data.frames) {
        pending = false; setFrames(data.frames);
        if (data.frames>=90) finish.current();
        return;
      }
      if(scored){
        if(!data.saved){result=data;ws.send(JSON.stringify(performance.now()-ended));return;}
        cleanup();setModel("");refresh(n=>n+1);acceptPrediction(result);return;
      }
      const pred:Sign|null = data.prediction;
      cleanup();
      if (test && target) {
        setTrials(old=>[...old,{target:target.id,prediction:pred?.id??null,ms:Math.round(performance.now()-ended)}]);
      }
      acceptPrediction(data);
    };
    ws.onerror = ()=>fail("Cannot connect to the local server.");
    ws.onclose = ()=>fail("Connection closed. Try again.");
  }
  async function compose() {
    const attempt = session.current;
    setStage("editing");
    try {
      const data = await (await post("/sentence",{signs:signs.map(s=>s.id)})).json();
      if (attempt !== session.current) return;
      setSentence(data.text);
      setStatus(data.corrected?"Review the suggested sentence before speaking.":"Original words retained. Edit before speaking.");
    } catch(e) {setStatus(String(e));}
    finally {setStage("idle");}
  }
  function download() {
    const measured=trials.flatMap(t=>t.ms==null?[]:[t.ms]);
    const result = {participant:pilot?person:crypto.randomUUID(),model_id:model, vocabulary:vocab.length, prompts:list.length, subset:cameraModel||subset,
      trials, hits, missed, accuracy:hits/trials.length, coverage:trials.length/list.length,
      timeouts:trials.length-measured.length, meanResponseMs:measured.length?measured.reduce((a,b)=>a+b,0)/measured.length:null};
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(result,null,2)],{type:"application/json"}));
    link.download = "isl-trials-"+result.participant+".json"; link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  }
  return <main>
    <header><small>INDIAN SIGN LANGUAGE · LOCAL{demo50?" · 50-SIGN DEMO":contextual?" · 500 SIGNS · HANDS, POSE AND FACE":amrita?" · 500 SIGNS · AMRITA EVALUATION":cameraModel?" · 500 SIGNS · CAMERA TEST":adapt?" · 500 SIGNS · AUTOMATIC HAND ORIENTATION":fullModel?" · 500 SIGNS":mixed?" · MIXED PILOT":""}</small><h1>Sign to speech</h1></header>
    <nav><button disabled={busy || !test} onClick={()=>setTest(false)}>Conversation</button>
      <button disabled={busy || test} onClick={()=>{setOptions([]);setTest(true)}}>Webcam test</button></nav>
    {demo50 && !test && <details open><summary>Supported words ({vocab.length})</summary>
      <p>{vocab.map(v=>v.word).join(" · ")}</p></details>}
    <div className="grid"><section>
      {fullModel && <label><input type="checkbox" disabled={busy} checked={leftMode}
        onChange={e=>setLeftMode(e.target.checked)}/> Left-hand mode (experimental)</label>}
      {(adapt || cameraModel) && <p>Experimental recognition. Review the word before speaking it.</p>}
      <video ref={video} muted playsInline/>
      <p aria-live="polite">{status}</p>
      {!camera ? <button disabled={busy} onClick={start}>Start camera</button> :
        <><button className="secondary" onClick={stop}>Stop camera</button>
        {stage==="recording" ? <button disabled={frames<8} onClick={()=>finish.current()}>Finish sign ({frames}/90)</button> :
          <button disabled={busy || (test ? !target || (pilot && !model) : signs.length>=40)} onClick={record}>Record sign</button>}</>}
      {!test && <>
        <input hidden ref={fileInput} type="file" accept=".mp4,.mov,.avi,.mkv,.webm,.m4v"
          onChange={e=>{const file=e.target.files?.[0]; e.target.value=""; if(file) void upload(file);}}/>
        <button disabled={busy || signs.length>=40} onClick={()=>fileInput.current?.click()}>
          {stage==="uploading"?"Recognizing…":"Upload video"}
        </button>
        <p>Choose a clip of one sign (1–15 seconds, up to 100 MB). Processed locally on this Mac.</p>
      </>}
      <p>Keep your hands and shoulders visible. Each recording adds at most one word. Record again to repeat it.</p>
    </section>
    {test ? <section><h2>{pilot?"30-sign pilot":"New participant"}</h2>
      {pilot && <><label>Participant <select disabled={busy} value={person} onChange={e=>{
        setPerson(e.target.value);setModel("");setTrials([]);
      }}>{["1","2","3"].map(n=><option key={n}>{n}</option>)}</select></label>
      <p>First attempts save automatically. Use a different person for each number.</p><p>{gate}</p></>}
      <p>Use a volunteer who was absent from training. One attempt per prompt. No video is saved.</p>
      {cameraModel?<p>30 prompts · All {demo50?50:500} words remain possible predictions.</p>:<label><input type="checkbox" disabled={busy || !!trials.length || !demoCount} checked={subset}
        onChange={e=>setSubset(e.target.checked)}/> Validation shortlist ({demoCount})</label>}
      <h3>{!camera?"Start camera to see prompts":target?"Sign “"+target.word+"”":"Session complete"}</h3>
      <p>{trials.length} of {list.length} tried · {hits} correct · {missed} missed · {trials.length-hits-missed} wrong</p>
      {!!trials.length && <p>{(100*hits/trials.length).toFixed(1)}% accuracy · Last response {trials[trials.length-1].ms==null?"timeout":Math.round(trials[trials.length-1].ms!)+" ms"}</p>}
      <button disabled={!trials.length || busy} onClick={download}>Save results</button>
      {!pilot && <button className="secondary" disabled={!trials.length || busy} onClick={()=>{if(confirm("Clear these results for a new participant?")) setTrials([]);}}>New participant</button>}
    </section> : <section><h2>Recognized words</h2>
      {!!options.length && <div className="suggestions">
        <strong>Uncertain suggestions</strong>
        <p>Nothing was added. Choose a word only if it matches the sign, or try another clip.</p>
        {options.map(item=><button className="secondary" key={item.id} disabled={busy || signs.length>=40}
          onClick={()=>{setSigns(old=>[...old,item]);setOptions([]);setSentence("");setStatus("Manually selected "+item.word);}}>
          {item.word} · {((item.confidence??0)*100).toFixed(1)}%</button>)}
        <button className="secondary" onClick={()=>setOptions([])}>Dismiss</button>
      </div>}
      <p className="words">{signs.map(s=>s.word).join(" · ") || "Waiting for a sign"}</p>
      {cameraModel && signs.length>0 && <label>Correct the last word
        <select disabled={busy} value={signs[signs.length-1].id} onChange={e=>{
          const replacement=vocab.find(s=>s.id===e.target.value);
          if(!replacement) return;
          setSigns(old=>[...old.slice(0,-1),replacement]);setSentence("");setOptions([]);
          setStatus("Changed last word to "+replacement.word+".");
        }}>{vocab.map(v=><option value={v.id} key={v.id}>{v.word}</option>)}</select>
      </label>}
      <button className="secondary" disabled={busy||!signs.length} onClick={()=>{setSigns(signs.slice(0,-1));setSentence("");}}>Undo</button>
      <button className="secondary" disabled={busy||!signs.length} onClick={()=>{setSigns([]);setSentence("");}}>Clear</button>
      <button disabled={busy||!signs.length} onClick={compose}>Form sentence</button>
      <label>Review sentence<textarea maxLength={500} disabled={busy||!signs.length} value={sentence} onChange={e=>setSentence(e.target.value)}/></label>
      <button disabled={busy||!sentence.trim()} onClick={()=>speak(sentence)}>Speak sentence</button>
      {!cameraModel && <label><input type="checkbox" disabled={busy} checked={automatic} onChange={e=>setAutomatic(e.target.checked)}/> Speak each recognized word</label>}
      <details><summary>Vocabulary ({vocab.length})</summary>{vocab.map(v=><span key={v.id}>{v.word}{v.demo?" ★":""} · </span>)}</details>
    </section>}</div>
  </main>;
}
createRoot(document.getElementById("root")!).render(<App/>);
