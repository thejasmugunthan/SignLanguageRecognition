import React, {useEffect, useRef, useState} from "react";
import {createRoot} from "react-dom/client";
import "./style.css";

function App() {
  const video = useRef<HTMLVideoElement>(null);
  const socket = useRef<WebSocket | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const timer = useRef<number | null>(null);
  const auto = useRef(false);
  const [automatic, setAutomatic] = useState(false);
  const [sign, setSign] = useState("");
  const [status, setStatus] = useState("Stopped");
  const [running, setRunning] = useState(false);
  const generation = useRef(0);
  function speak(text: string) {
    if ("speechSynthesis" in window && text) {
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
    }
  }
  function stop() {
    generation.current++;
    if (timer.current !== null) window.clearInterval(timer.current);
    timer.current = null;
    socket.current?.close();
    socket.current = null;
    stream.current?.getTracks().forEach(track => track.stop());
    stream.current = null;
    if (video.current) video.current.srcObject = null;
    setRunning(false);
  }
  useEffect(() => () => {
    generation.current++;
    if (timer.current !== null) window.clearInterval(timer.current);
    socket.current?.close();
    stream.current?.getTracks().forEach(t => t.stop());
  }, []);
  async function start() {
    const session = ++generation.current;
    setStatus("Connecting");
    setRunning(true);
    try {
      const media = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
      if (session !== generation.current) { media.getTracks().forEach(t => t.stop()); return; }
      stream.current = media;
      if (video.current) { video.current.srcObject = media; await video.current.play(); }
      if (session !== generation.current) return;
      const ws = new WebSocket("ws://127.0.0.1:8000/ws/recognize");
      socket.current = ws;
      const canvas = document.createElement("canvas");
      canvas.width = 640; canvas.height = 480;
      let busy = false;
      ws.onopen = () => {
        setStatus("Recognizing");
        timer.current = window.setInterval(() => {
          if (busy || ws.readyState !== WebSocket.OPEN || !video.current?.videoWidth) return;
          const ctx = canvas.getContext("2d");
          if (!ctx) return;
          ctx.drawImage(video.current, 0, 0, 640, 480);
          busy = true;
          canvas.toBlob(blob => {
            if (blob && ws.readyState === WebSocket.OPEN) ws.send(blob);
            else busy = false;
          }, "image/jpeg", 0.75);
        }, 66);
      };
      ws.onmessage = event => {
        busy = false;
        const data = JSON.parse(event.data);
        if (data.error) { stop(); setStatus(data.error); return; }
        if (data.prediction) {
          setSign(data.prediction.sign);
          if (auto.current) speak(data.prediction.sign);
        }
      };
      ws.onclose = () => { if (socket.current === ws) { stop(); setStatus("Connection closed"); } };
      ws.onerror = () => { if (socket.current === ws) { stop(); setStatus("Cannot connect to backend"); } };
    } catch (err) {
      if (session === generation.current) { stop(); setStatus(String(err)); }
    }
  }
  return <main>
    <h1>Indian Sign Language</h1>
    <p>Recognize one isolated sign at a time.</p>
    <video ref={video} muted playsInline />
    <section aria-live="polite"><strong>{sign || "Waiting for a sign"}</strong><p>{status}</p></section>
    <button disabled={running} onClick={start}>Start camera</button>
    <button disabled={!running} onClick={() => {stop(); setStatus("Stopped");}}>Stop</button>
    <button disabled={!sign} onClick={() => speak(sign)}>Speak</button>
    <label><input type="checkbox" checked={automatic} onChange={e => {
      auto.current = e.target.checked; setAutomatic(e.target.checked);
    }}/> Automatic speech</label>
  </main>;
}
createRoot(document.getElementById("root")!).render(<App/>);

