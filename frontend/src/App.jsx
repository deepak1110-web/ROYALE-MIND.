import React, { useEffect, useState } from 'react'
import PhaserBattleArena from './components/PhaserBattleArena.jsx'

const API_BASE = ''

function LineChart({ data, dataKey, color, label }) {
  if (!data || data.length === 0) {
    return (
      <div className="card">
        <h2>{label}</h2>
        <p className="muted">No genuine data recorded yet. Run training to stream live metrics.</p>
      </div>
    )
  }
  const vals = data.map((d) => Number(d[dataKey] ?? 0))
  const minV = Math.min(...vals)
  const maxV = Math.max(...vals)
  const span = Math.max(1e-5, maxV - minV)
  const w = 360
  const h = 110
  const pts = vals
    .map((v, i) => {
      const x = vals.length === 1 ? w / 2 : (i / (vals.length - 1)) * (w - 20) + 10
      const y = h - 12 - ((v - minV) / span) * (h - 24)
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
  const latest = vals[vals.length - 1]
  return (
    <div className="card">
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <h2>{label}</h2>
        <span style={{ color, fontWeight: 700 }}>{latest.toFixed(4)}</span>
      </div>
      <svg width="100%" viewBox={`0 0 ${w} ${h}`} style={{ background: '#0e131e', borderRadius: 8 }}>
        <polyline fill="none" stroke={color} strokeWidth="2.5" points={pts} />
      </svg>
      <div className="row muted" style={{ justifyContent: 'space-between', marginTop: 4, fontSize: 11 }}>
        <span>min: {minV.toFixed(3)}</span>
        <span>points: {vals.length}</span>
        <span>max: {maxV.toFixed(3)}</span>
      </div>
    </div>
  )
}

export default function App() {
  const [tab, setTab] = useState('home')
  const [health, setHealth] = useState(null)
  const [cards, setCards] = useState([])
  const [checkpoints, setCheckpoints] = useState([])
  const [training, setTraining] = useState({ status: 'idle', stage: 'none', latest_metrics: {}, history: [] })
  const [evalReports, setEvalReports] = useState({})
  const [battleState, setBattleState] = useState(null)

  // Training form controls
  const [trainStage, setTrainStage] = useState('self_play')
  const [demoEpisodes, setDemoEpisodes] = useState(32)
  const [ppoUpdates, setPpoUpdates] = useState(16)

  // Battle controls
  const [battleMode, setBattleMode] = useState('neural')
  const [battleStrategy, setBattleStrategy] = useState('balanced')
  const [selectedCheckpoint, setSelectedCheckpoint] = useState('')
  const [selectedSlot, setSelectedSlot] = useState(0)
  const [phaserFps, setPhaserFps] = useState(0)

  // Vision controls
  const [visionResult, setVisionResult] = useState(null)
  const [visionError, setVisionError] = useState('')
  const [visionBusy, setVisionBusy] = useState(false)

  const refreshCore = async () => {
    try {
      const [hRes, cRes, ckRes, tRes, evRes] = await Promise.all([
        fetch(`${API_BASE}/api/health`),
        fetch(`${API_BASE}/api/cards`),
        fetch(`${API_BASE}/api/checkpoints`),
        fetch(`${API_BASE}/api/training/status`),
        fetch(`${API_BASE}/api/evaluation/reports`),
      ])
      if (hRes.ok) setHealth(await hRes.json())
      if (cRes.ok) setCards((await cRes.json()).cards || [])
      if (ckRes.ok) setCheckpoints((await ckRes.json()).checkpoints || [])
      if (tRes.ok) setTraining(await tRes.json())
      if (evRes.ok) setEvalReports((await evRes.json()).reports || {})
    } catch (e) {
      console.error(e)
    }
  }

  useEffect(() => {
    refreshCore()
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const wsTrain = new WebSocket(`${proto}://${window.location.host}/ws/training`)
    wsTrain.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data)
        if (msg.type === 'snapshot') {
          setTraining(msg)
        } else if (msg.type === 'metrics') {
          setTraining((prev) => ({
            ...prev,
            status: msg.status,
            stage: msg.stage,
            latest_metrics: msg.data,
            history: [...(prev.history || []).slice(-119), msg.data],
          }))
        } else if (msg.type === 'status') {
          setTraining((prev) => ({ ...prev, status: msg.status, stage: msg.stage, error: msg.error }))
          refreshCore()
        }
      } catch {}
    }

    const wsBattle = new WebSocket(`${proto}://${window.location.host}/ws/battle`)
    wsBattle.onmessage = (evt) => {
      try {
        setBattleState(JSON.parse(evt.data))
      } catch {}
    }

    return () => {
      wsTrain.close()
      wsBattle.close()
    }
  }, [])

  // Keyboard hotkeys [1-4] for card selection in Battle Arena
  useEffect(() => {
    const onKeyDown = (e) => {
      if (tab !== 'battle') return
      if (['1', '2', '3', '4'].includes(e.key)) {
        setSelectedSlot(Number(e.key) - 1)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [tab])

  const deployCard = async (wx, wy) => {
    if (!battleState || !battleState.active || battleState.mode === 'ai_vs_ai') return
    await fetch(`${API_BASE}/api/battle/action`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ card_slot: selectedSlot, world_x: wx, world_y: wy }),
    })
  }

  const togglePause = async () => {
    if (!battleState?.active) return
    const endpoint = battleState.paused ? 'resume' : 'pause'
    const res = await fetch(`${API_BASE}/api/battle/${endpoint}`, { method: 'POST' })
    if (res.ok) setBattleState(await res.json())
  }

  const changeSpeed = async (spd) => {
    const res = await fetch(`${API_BASE}/api/battle/speed`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ speed: spd }),
    })
    if (res.ok) setBattleState(await res.json())
  }

  const startBattle = async () => {
    await fetch(`${API_BASE}/api/battle/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        mode: battleMode,
        strategy: battleStrategy,
        checkpoint_path: selectedCheckpoint || null,
      }),
    })
  }

  const startTraining = async () => {
    await fetch(`${API_BASE}/api/training/start`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        stage: trainStage,
        demo_episodes: Number(demoEpisodes),
        ppo_updates: Number(ppoUpdates),
      }),
    })
    refreshCore()
  }

  const controlTraining = async (cmd) => {
    await fetch(`${API_BASE}/api/training/${cmd}`, { method: 'POST' })
    refreshCore()
  }

  const runEval = async () => {
    await fetch(`${API_BASE}/api/evaluation/run`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ checkpoint_path: selectedCheckpoint || null, episodes_per_opponent: 5 }),
    })
    refreshCore()
  }

  const uploadVisionImage = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    setVisionBusy(true)
    setVisionError('')
    try {
      const form = new FormData()
      form.append('file', file)
      const res = await fetch(`${API_BASE}/api/vision/analyze-upload`, { method: 'POST', body: form })
      if (!res.ok) throw new Error(await res.text())
      setVisionResult(await res.json())
    } catch (err) {
      setVisionError(String(err))
    } finally {
      setVisionBusy(false)
    }
  }

  const captureVision = async (endpoint) => {
    setVisionBusy(true)
    setVisionError('')
    try {
      const res = await fetch(`${API_BASE}/api/vision/${endpoint}`, { method: 'POST' })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Capture failed')
      setVisionResult(data)
    } catch (err) {
      setVisionError(String(err))
    } finally {
      setVisionBusy(false)
    }
  }

  const hw = health?.hardware || {}
  const arch = health?.architecture || {}
  const finalEval = evalReports['stage5_final_eval.json'] || evalReports['stage2_imitation_eval.json'] || evalReports['stage1_random_eval.json']

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <h1>ROYALE-MIND</h1>
          <p>Autonomous Clash Royale AI</p>
        </div>
        {[
          ['home', 'Home Overview'],
          ['battle', 'Battle Arena'],
          ['training', 'Training Lab'],
          ['analysis', 'AI Evaluation & Analysis'],
          ['vision', 'Real Clash Companion'],
          ['settings', 'Model & Cards'],
        ].map(([id, label]) => (
          <button key={id} className={`nav-btn ${tab === id ? 'active' : ''}`} onClick={() => setTab(id)}>
            {label}
          </button>
        ))}

        <div style={{ marginTop: 'auto', padding: 10, borderTop: '1px solid var(--border)' }}>
          <div className="muted" style={{ fontSize: 11 }}>Compute Device</div>
          <div style={{ fontSize: 12, fontWeight: 700, marginTop: 3 }}>
            {hw.selected_device === 'cuda' ? `CUDA (${hw.gpu_name})` : 'CPU Fallback'}
          </div>
          <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>
            Trainable Params: {arch.trainable_parameters?.toLocaleString() || '...'}
          </div>
        </div>
      </aside>

      <main className="content">
        {tab === 'home' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
            <div className="card">
              <div className="row" style={{ justifyContent: 'space-between' }}>
                <div>
                  <h2 style={{ fontSize: 22, color: 'var(--gold)' }}>ROYALE-MIND Research & Gaming Platform</h2>
                  <p className="muted">
                    PyTorch CNN + MLP Actor-Critic trained from scratch via Imitation Learning, PPO, and Self-Play.
                  </p>
                </div>
                <span className={`badge ${health?.best_checkpoint ? 'badge-green' : 'badge-amber'}`}>
                  {health?.best_checkpoint ? `Model Ready: ${health.best_checkpoint}` : 'No Trained Checkpoint Yet'}
                </span>
              </div>
              <div className="row" style={{ marginTop: 14 }}>
                <button className="btn" onClick={() => setTab('battle')}>Enter Battle Arena</button>
                <button className="btn btn-green" onClick={() => setTab('training')}>Open Training Lab</button>
                <button className="btn btn-secondary" onClick={() => setTab('analysis')}>Inspect AI Analysis</button>
                <button className="btn btn-secondary" onClick={() => setTab('vision')}>Mode B Vision Companion</button>
              </div>
            </div>

            <div className="grid-4">
              <div className="card">
                <div className="muted">PyTorch & GPU</div>
                <div className="metric-val" style={{ fontSize: 18 }}>{hw.selected_device?.toUpperCase() || 'Loading'}</div>
                <div className="muted">{hw.gpu_name || 'CPU'} ({hw.vram_total_mb || 0} MB)</div>
              </div>
              <div className="card">
                <div className="muted">Network Parameters</div>
                <div className="metric-val">{arch.trainable_parameters?.toLocaleString() || '-'}</div>
                <div className="muted">{arch.model_size_mb || '-'} MB (&lt; 10M limit)</div>
              </div>
              <div className="card">
                <div className="muted">Saved Checkpoints</div>
                <div className="metric-val">{checkpoints.length}</div>
                <div className="muted">Training status: {training.status}</div>
              </div>
              <div className="card">
                <div className="muted">Latest Eval Win Rate</div>
                <div className="metric-val" style={{ color: 'var(--green)' }}>
                  {finalEval ? `${(finalEval.win_rate * 100).toFixed(1)}%` : 'Not Run'}
                </div>
                <div className="muted">{finalEval ? `${finalEval.total_matches} held-out matches` : 'Run eval to measure'}</div>
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <h2>Stage Comparison (Genuine Evaluation Logs)</h2>
                <table>
                  <thead>
                    <tr>
                      <th>Stage Report</th>
                      <th>Win Rate</th>
                      <th>Avg Reward</th>
                      <th>Invalid %</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(evalReports).filter(([k]) => k !== 'full_pipeline_summary.json').map(([k, rep]) => (
                      <tr key={k}>
                        <td>{k}</td>
                        <td>{(rep.win_rate * 100).toFixed(1)}%</td>
                        <td>{rep.avg_reward}</td>
                        <td>{rep.invalid_action_pct}%</td>
                      </tr>
                    ))}
                    {Object.keys(evalReports).length === 0 && (
                      <tr><td colSpan="4" className="muted">No evaluation reports saved yet.</td></tr>
                    )}
                  </tbody>
                </table>
              </div>

              <div className="card">
                <h2>Desktop Pygame Arena Launch</h2>
                <p className="muted" style={{ lineHeight: 1.6 }}>
                  For 60 FPS desktop gameplay with full vector rendering and keyboard/mouse controls, launch directly in Windows terminal:
                </p>
                <pre style={{ background: '#0c101a', padding: 12, borderRadius: 8, marginTop: 10, fontSize: 12, overflowX: 'auto' }}>
{`.venv\\Scripts\\python.exe main.py`}
                </pre>
                <p className="muted" style={{ marginTop: 8 }}>
                  Or use the live WebSocket Battle Arena tab right here in the browser.
                </p>
              </div>
            </div>
          </div>
        )}

        {tab === 'battle' && (
          <div className="grid-2" style={{ gridTemplateColumns: '460px 1fr' }}>
            <div className="card">
              <div className="row" style={{ justifyContent: 'space-between', marginBottom: 10 }}>
                <h2 style={{ marginBottom: 0 }}>Phaser 3 Battle Arena</h2>
                <span className="badge badge-blue">{phaserFps || 60} FPS</span>
              </div>
              <div className="row" style={{ marginBottom: 10 }}>
                <select value={battleMode} onChange={(e) => setBattleMode(e.target.value)}>
                  <option value="neural">Human vs Neural AI</option>
                  <option value="baseline">Human vs Scripted Baseline</option>
                  <option value="ai_vs_ai">AI vs Scripted (Spectate)</option>
                </select>
                {battleMode !== 'neural' ? (
                  <select value={battleStrategy} onChange={(e) => setBattleStrategy(e.target.value)}>
                    <option value="balanced">Balanced</option>
                    <option value="defensive">Defensive</option>
                    <option value="offensive">Offensive</option>
                    <option value="resource">Resource</option>
                  </select>
                ) : (
                  <select value={selectedCheckpoint} onChange={(e) => setSelectedCheckpoint(e.target.value)}>
                    <option value="">Auto Best Model</option>
                    {checkpoints.map((c) => <option key={c.path} value={c.path}>{c.name}</option>)}
                  </select>
                )}
                <button className="btn btn-green" onClick={startBattle}>
                  {battleState?.active ? 'Restart' : 'Start Match'}
                </button>
              </div>

              <div className="row" style={{ marginBottom: 10, justifyContent: 'space-between' }}>
                <div className="row">
                  <button className="btn btn-secondary" onClick={togglePause} disabled={!battleState?.active}>
                    {battleState?.paused ? 'Resume' : 'Pause'}
                  </button>
                  {[0.5, 1.0, 1.5, 2.0].map((spd) => (
                    <button
                      key={spd}
                      className={`btn ${(battleState?.speed || 1.0) === spd ? '' : 'btn-secondary'}`}
                      style={{ padding: '6px 10px' }}
                      onClick={() => changeSpeed(spd)}
                    >
                      {spd}x
                    </button>
                  ))}
                </div>
                <span className="muted" style={{ fontSize: 11 }}>Hotkeys: [1-4] + Click Arena</span>
              </div>

              <PhaserBattleArena
                battleState={battleState}
                selectedCard={battleState?.player?.hand?.[selectedSlot] || null}
                onDeploy={deployCard}
                onFps={setPhaserFps}
              />

              {battleState && (
                <div style={{ marginTop: 10 }}>
                  <div className="row" style={{ justifyContent: 'space-between', marginBottom: 4 }}>
                    <span>Elixir: <strong style={{ color: 'var(--purple)' }}>{battleState.player?.elixir?.toFixed(1)} / 10</strong></span>
                    <span className={`badge ${battleState.double_elixir ? 'badge-amber' : 'badge-blue'}`}>
                      {battleState.double_elixir ? '2x ELIXIR' : '1x ELIXIR'}
                    </span>
                  </div>
                  <div style={{ height: 10, background: '#0c101a', borderRadius: 6, overflow: 'hidden', border: '1px solid var(--border)' }}>
                    <div
                      style={{
                        width: `${Math.min(100, ((battleState.player?.elixir || 0) / 10) * 100)}%`,
                        height: '100%',
                        background: battleState.double_elixir ? 'linear-gradient(90deg, #c05cff, #ff6bd6)' : 'var(--purple)',
                        transition: 'width 0.08s linear',
                      }}
                    />
                  </div>
                  <div className="hand-cards">
                    {(battleState.player?.hand || []).map((c) => {
                      const canAfford = (battleState.player?.elixir || 0) >= c.cost
                      return (
                        <div
                          key={c.slot}
                          className={`hand-card ${selectedSlot === c.slot ? 'selected' : ''} ${!canAfford ? 'disabled' : ''}`}
                          onClick={() => setSelectedSlot(c.slot)}
                        >
                          <img
                            src={`/assets/cards/${c.card_id}.png`}
                            alt={c.name}
                            style={{ width: 38, height: 38, borderRadius: 6, marginBottom: 4 }}
                          />
                          <div style={{ fontSize: 11, fontWeight: 700 }}>{c.name}</div>
                          <div className="muted" style={{ fontSize: 10 }}>[{c.slot + 1}] {c.cost} Elixir</div>
                        </div>
                      )
                    })}
                  </div>
                  {battleState.player?.next_card && (
                    <div className="muted" style={{ marginTop: 6, fontSize: 11 }}>
                      Next Card: <strong>{battleState.player.next_card.name}</strong> ({battleState.player.next_card.cost} Elixir)
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="card">
              <h2>Live Match Telemetry</h2>
              {battleState ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  <div className="row" style={{ justifyContent: 'space-between' }}>
                    <span className={`badge ${battleState.is_neural ? (battleState.is_trained ? 'badge-green' : 'badge-amber') : 'badge-blue'}`}>
                      {battleState.opponent_label}
                    </span>
                    <span style={{ fontSize: 20, fontWeight: 700 }}>
                      Blue {battleState.player?.crowns} : {battleState.opponent?.crowns} Red  ({battleState.remaining_time?.toFixed(0)}s)
                    </span>
                  </div>

                  {battleState.done && (
                    <div className="card" style={{ background: '#1c263b', borderColor: 'var(--gold)' }}>
                      <strong>Match Ended:</strong> Winner = {battleState.winner === 0 ? 'Player (Blue)' : battleState.winner === 1 ? 'Opponent (Red)' : 'Draw'} ({battleState.end_reason})
                    </div>
                  )}

                  {battleState.ai_status && (
                    <div className="card" style={{ background: '#0e131e' }}>
                      <div><strong>Device:</strong> {battleState.ai_status.device} | <strong>Latency:</strong> {battleState.ai_status.last_latency_ms} ms</div>
                      <div><strong>Critic Value V(s):</strong> {battleState.ai_status.last_value} | <strong>Latest:</strong> {battleState.ai_status.last_decision}</div>
                    </div>
                  )}

                  <div>
                    <h2 style={{ marginBottom: 6 }}>Action Log</h2>
                    <div style={{ maxHeight: 340, overflowY: 'auto', fontSize: 12, background: '#0e131e', padding: 10, borderRadius: 8 }}>
                      {(battleState.action_log || []).slice().reverse().map((a, idx) => (
                        <div key={idx} className="muted" style={{ padding: '2px 0' }}>
                          [{a.time}s] P{a.player_id} played <strong>{a.card_id}</strong> ({a.cost}) @ ({a.canon_x}, {a.canon_y})
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              ) : (
                <p className="muted">Press Start Match to play against the Neural AI or Scripted Baseline in real time.</p>
              )}
            </div>
          </div>
        )}

        {tab === 'training' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div className="card">
              <div className="row" style={{ justifyContent: 'space-between' }}>
                <div>
                  <h2>Training Lab Controls</h2>
                  <p className="muted">Runs independently in background thread with safe atomic checkpointing.</p>
                </div>
                <span className={`badge ${training.status === 'running' ? 'badge-green' : 'badge-blue'}`}>
                  {training.status.toUpperCase()} ({training.stage})
                </span>
              </div>

              <div className="row" style={{ marginTop: 14 }}>
                <label className="muted">Stage:</label>
                <select value={trainStage} onChange={(e) => setTrainStage(e.target.value)}>
                  <option value="stage1">Stage 1: Random Baseline Eval</option>
                  <option value="imitation">Stage 2: Demo Gen + Imitation</option>
                  <option value="ppo">Stage 3: PPO RL</option>
                  <option value="self_play">Stage 4: PPO + Self-Play Pool</option>
                  <option value="full">Full Pipeline (Stages 1-5)</option>
                </select>
                <label className="muted">Demo Eps:</label>
                <input type="number" value={demoEpisodes} onChange={(e) => setDemoEpisodes(e.target.value)} style={{ width: 70 }} />
                <label className="muted">PPO Updates:</label>
                <input type="number" value={ppoUpdates} onChange={(e) => setPpoUpdates(e.target.value)} style={{ width: 70 }} />

                <button className="btn btn-green" onClick={startTraining} disabled={training.status === 'running'}>Start</button>
                <button className="btn btn-secondary" onClick={() => controlTraining('pause')} disabled={training.status !== 'running'}>Pause</button>
                <button className="btn btn-secondary" onClick={() => controlTraining('resume')} disabled={training.status !== 'paused'}>Resume</button>
                <button className="btn btn-danger" onClick={() => controlTraining('stop')}>Stop</button>
              </div>
              {training.error && <p style={{ color: 'var(--red)', marginTop: 8 }}>{training.error}</p>}
            </div>

            <div className="grid-2">
              <LineChart data={training.history} dataKey="win_rate" color="#3ed686" label="Training Win Rate" />
              <LineChart data={training.history} dataKey="avg_reward" color="#40a5ff" label="Average Episode Reward" />
              <LineChart data={training.history} dataKey="policy_loss" color="#f6c445" label="PPO Policy Loss" />
              <LineChart data={training.history} dataKey="value_loss" color="#c05cff" label="Critic Value Loss" />
            </div>

            <div className="card">
              <h2>Saved Checkpoints</h2>
              <table>
                <thead>
                  <tr><th>File</th><th>Stage</th><th>Win Rate</th><th>Params</th><th>Size</th></tr>
                </thead>
                <tbody>
                  {checkpoints.map((c) => (
                    <tr key={c.path}>
                      <td>{c.name}</td>
                      <td>{c.metadata?.training_stage || '-'}</td>
                      <td>{c.metadata?.win_rate != null ? `${(c.metadata.win_rate * 100).toFixed(1)}%` : '-'}</td>
                      <td>{c.metadata?.trainable_parameters?.toLocaleString() || '-'}</td>
                      <td>{c.size_mb} MB</td>
                    </tr>
                  ))}
                  {checkpoints.length === 0 && <tr><td colSpan="5" className="muted">No checkpoints saved yet.</td></tr>}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === 'analysis' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div className="card row" style={{ justifyContent: 'space-between' }}>
              <div>
                <h2>AI Evaluation & Behavioral Analysis</h2>
                <p className="muted">Measured on held-out seeds separate from training data.</p>
              </div>
              <div className="row">
                <select value={selectedCheckpoint} onChange={(e) => setSelectedCheckpoint(e.target.value)}>
                  <option value="">Auto-select Best Checkpoint</option>
                  {checkpoints.map((c) => <option key={c.path} value={c.path}>{c.name}</option>)}
                </select>
                <button className="btn" onClick={runEval}>Run Held-Out Eval</button>
              </div>
            </div>

            {finalEval ? (
              <>
                <div className="grid-4">
                  <div className="card"><div className="muted">Win Rate</div><div className="metric-val" style={{ color: 'var(--green)' }}>{(finalEval.win_rate * 100).toFixed(1)}%</div></div>
                  <div className="card"><div className="muted">Avg Tower Dmg Dealt</div><div className="metric-val">{finalEval.avg_tower_damage_dealt}</div></div>
                  <div className="card"><div className="muted">Elixir Efficiency (Dmg/Elx)</div><div className="metric-val">{finalEval.elixir_efficiency}</div></div>
                  <div className="card"><div className="muted">Illegal Action %</div><div className="metric-val">{finalEval.invalid_action_pct}%</div></div>
                </div>

                <div className="grid-2">
                  <div className="card">
                    <h2>Per-Opponent Performance</h2>
                    <table>
                      <thead><tr><th>Opponent</th><th>W-L-D</th><th>Win Rate</th><th>Avg Reward</th><th>Dmg Dealt</th></tr></thead>
                      <tbody>
                        {Object.entries(finalEval.per_opponent || {}).map(([opp, st]) => (
                          <tr key={opp}>
                            <td>{opp}</td>
                            <td>{st.wins}-{st.losses}-{st.draws}</td>
                            <td>{(st.win_rate * 100).toFixed(1)}%</td>
                            <td>{st.avg_reward}</td>
                            <td>{st.avg_tower_damage_dealt}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div className="card">
                    <h2>Deployment Heatmap (16 x 9 Canonical Arena)</h2>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(9, 1fr)', gap: 2, marginTop: 8 }}>
                      {(finalEval.deployment_heatmap || []).flat().map((cnt, idx) => {
                        const maxH = Math.max(1, ...(finalEval.deployment_heatmap || []).flat())
                        const alpha = Math.min(1, cnt / maxH)
                        return (
                          <div
                            key={idx}
                            title={`Plays: ${cnt}`}
                            style={{
                              height: 16,
                              background: cnt === 0 ? '#111622' : `rgba(64, 165, 255, ${0.2 + 0.8 * alpha})`,
                              borderRadius: 2,
                            }}
                          />
                        )
                      })}
                    </div>
                  </div>
                </div>

                <div className="card">
                  <h2>Card Usage Distribution</h2>
                  <div className="grid-4">
                    {Object.entries(finalEval.card_usage || {}).map(([cid, cnt]) => (
                      <div key={cid} className="card" style={{ background: '#0e131e', padding: 10 }}>
                        <div style={{ fontWeight: 700 }}>{cid}</div>
                        <div className="muted">{cnt} deployments</div>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <div className="card"><p className="muted">No evaluation report available yet. Click Run Held-Out Eval above.</p></div>
            )}
          </div>
        )}

        {tab === 'vision' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div className="card">
              <h2>Mode B — Real Clash Royale AI Companion (Observation & Overlay Only)</h2>
              <p className="muted" style={{ marginBottom: 12 }}>
                Automatic game input is strictly disabled. Reports confidence and explicit uncertainty rather than fabricating detections.
              </p>
              <div className="row">
                <input type="file" accept="image/*" onChange={uploadVisionImage} />
                <button className="btn btn-secondary" onClick={() => captureVision('capture-pc')} disabled={visionBusy}>Capture PC Screen</button>
                <button className="btn btn-secondary" onClick={() => captureVision('capture-android')} disabled={visionBusy}>Capture Android (ADB)</button>
              </div>
              {visionError && <p style={{ color: 'var(--amber)', marginTop: 10 }}>{visionError}</p>}
            </div>

            {visionResult && (
              <div className="grid-2">
                <div className="card">
                  <h2>Recommendation Overlay</h2>
                  <img
                    src={`data:image/png;base64,${visionResult.overlay_png_base64}`}
                    alt="Vision Overlay"
                    style={{ maxWidth: '100%', borderRadius: 8, border: '1px solid var(--border)' }}
                  />
                </div>
                <div className="card">
                  <h2>Perception State & Uncertainty</h2>
                  <p><strong>{visionResult.recommendation?.text}</strong></p>
                  <p className="muted" style={{ marginTop: 6 }}>
                    Model: {visionResult.recommendation?.model_label} | Auto-Input: OFF
                  </p>
                  <div style={{ marginTop: 12 }}>
                    <div>Arena Confidence: {visionResult.vision?.arena?.confidence} ({visionResult.vision?.arena?.method})</div>
                    <div>Estimated Elixir: {visionResult.vision?.elixir?.value} (conf {visionResult.vision?.elixir?.confidence})</div>
                    <div style={{ marginTop: 10, color: 'var(--amber)' }}>
                      <strong>Uncertain Fields:</strong> {(visionResult.uncertainty?.uncertain_fields || []).join(', ') || 'None'}
                    </div>
                    <p className="muted" style={{ marginTop: 10, fontSize: 12 }}>
                      {visionResult.uncertainty?.domain_transfer_warning}
                    </p>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {tab === 'settings' && (
          <div className="card">
            <h2>Card Collection & Engine Specs</h2>
            <table>
              <thead>
                <tr><th>Name</th><th>Cost</th><th>Type</th><th>HP</th><th>Damage</th><th>Range</th><th>Speed</th><th>Role</th></tr>
              </thead>
              <tbody>
                {cards.map((c) => (
                  <tr key={c.card_id}>
                    <td><strong>{c.name}</strong></td>
                    <td>{c.elixir_cost}</td>
                    <td>{c.card_type}</td>
                    <td>{c.hp}</td>
                    <td>{c.damage}</td>
                    <td>{c.attack_range}</td>
                    <td>{c.move_speed}</td>
                    <td>{c.role_tag}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </main>
    </div>
  )
}
