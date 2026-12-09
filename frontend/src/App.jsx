import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
    Activity, AlertTriangle, ArrowUpRight, Bot, CheckCircle2, ChevronDown,
    ChevronRight, Clock3, Cloud, Command, Database, Download, FileVideo,
    Filter, Gauge, Home, Layers3, Menu, MessageSquare, Play, Radio,
    RefreshCw, Search, Send, Settings, Server, Shield, ShieldAlert,
    ShieldCheck, Signal, Sparkles, Upload, Video, X, Eye, Plane, BarChart3,
    ClipboardCheck, CircleDot, LoaderCircle, Info
} from 'lucide-react'
import {
    ResponsiveContainer, AreaChart, Area, CartesianGrid,
    XAxis, YAxis, Tooltip, BarChart, Bar
} from 'recharts'
import './App.css'
import DroneMap from './DroneMap'

const NAVIGATION = [
    { id: 'command', label: 'Command Center', icon: Home, group: 'Operations' },
    { id: 'fleet', label: 'Fleet Management', icon: Plane, group: 'Operations' },
    { id: 'live', label: 'Live Monitoring', icon: Radio, group: 'Operations' },
    { id: 'videos', label: 'Video Intelligence', icon: Video, group: 'Intelligence' },
    { id: 'analysis', label: 'AI Analysis', icon: Sparkles, group: 'Intelligence' },
    { id: 'alerts', label: 'Security Alerts', icon: ShieldAlert, group: 'Security' },
    { id: 'incidents', label: 'Incident Investigation', icon: ClipboardCheck, group: 'Security' },
    { id: 'assistant', label: 'AI Video Assistant', icon: Bot, group: 'Intelligence' },
    { id: 'analytics', label: 'Analytics & Reports', icon: BarChart3, group: 'Intelligence' },
    { id: 'settings', label: 'System Settings', icon: Settings, group: 'System' },
]

const API = {
    health: '/api/health',
    videos: '/api/videos',
    telemetry: '/api/telemetry',
    events: '/api/events',
    alerts: '/api/alerts',
}

async function request(url, options = {}) {
    const response = await fetch(url, options)
    const contentType = response.headers.get('content-type') || ''
    const data = contentType.includes('application/json')
        ? await response.json()
        : await response.text()

    if (!response.ok) {
        const message = typeof data === 'object'
            ? data.detail || data.message || `Request failed (${response.status})`
            : data || `Request failed (${response.status})`
        throw new Error(message)
    }
    return data
}

function asArray(value) {
    if (Array.isArray(value)) return value
    if (!value || typeof value !== 'object') return []
    for (const key of ['items', 'data', 'results', 'videos', 'alerts', 'events', 'telemetry', 'records', 'frames']) {
        if (Array.isArray(value[key])) return value[key]
    }
    return []
}

function getValue(object, keys, fallback = '—') {
    for (const key of keys) {
        const value = object?.[key]
        if (value !== undefined && value !== null && value !== '') return value
    }
    return fallback
}

function pretty(value) {
    return String(value ?? 'unknown').replaceAll('_', ' ').replace(/\b\w/g, letter => letter.toUpperCase())
}

function severityOf(item) {
    return String(getValue(item, ['severity', 'risk_level', 'priority'], 'low')).toLowerCase()
}

function formatDate(value) {
    if (!value || value === '—') return '—'
    const date = new Date(value)
    return Number.isNaN(date.getTime())
        ? String(value)
        : date.toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })
}

function batteryValue(item) {
    return getValue(item, ['battery_pct', 'battery', 'battery_percent', 'battery_percentage'], 'Not available')
}

function signalValue(item) {
    return getValue(item, ['signal_pct', 'signal', 'signal_strength', 'signal_percent'], 'Not available')
}

function extractedFrameCount(video) {
    return getValue(video, [
        'extracted_frame_count',
        'frames_extracted',
        'extracted_frames_count',
        'sampled_frame_count',
        'frame_count',
        'total_extracted_frames'
    ], '—')
}

function getFrameImage(frame) {
    const directUrl = getValue(frame, [
        'image_url',
        'thumbnail_url',
        'frame_url',
        'url',
        'image_uri'
    ], '')

    if (directUrl && typeof directUrl === 'string') {
        if (directUrl.startsWith('data:image/')) return directUrl
        if (directUrl.startsWith('http://') || directUrl.startsWith('https://') || directUrl.startsWith('/')) {
            return directUrl
        }
    }

    const base64 = getValue(frame, [
        'image_base64',
        'frame_base64',
        'thumbnail_base64',
        'frame_image_base64',
        'image_data',
        'frame_data',
        'jpeg_base64',
        'content_base64'
    ], '')

    if (typeof base64 !== 'string' || !base64) return ''

    if (base64.startsWith('data:image/')) return base64

    const mimeType = getValue(frame, ['mime_type', 'content_type', 'image_mime_type'], 'image/jpeg')
    return `data:${mimeType};base64,${base64}`
}

function MetricCard({ label, value, detail, icon: Icon, tone = 'blue' }) {
    return (
        <div className="metric-card">
            <div className={`metric-icon ${tone}`}><Icon size={19} /></div>
            <div className="metric-copy">
                <span>{label}</span>
                <strong>{value}</strong>
                <small>{detail}</small>
            </div>
        </div>
    )
}

function SectionHeading({ eyebrow, title, description, action }) {
    return (
        <div className="section-heading">
            <div>
                <div className="eyebrow">{eyebrow}</div>
                <h1>{title}</h1>
                <p>{description}</p>
            </div>
            {action}
        </div>
    )
}

function StatusPill({ value }) {
    const text = pretty(value)
    const normalized = String(value || '').toLowerCase()
    let tone = 'neutral'
    if (['online', 'connected', 'confirmed', 'completed', 'healthy', 'active'].some(word => normalized.includes(word))) tone = 'success'
    if (['critical', 'high', 'offline', 'failed', 'error', 'escalated'].some(word => normalized.includes(word))) tone = 'danger'
    if (['medium', 'pending', 'review', 'warning'].some(word => normalized.includes(word))) tone = 'warning'
    return <span className={`status-pill ${tone}`}><i />{text}</span>
}

function EmptyState({ icon: Icon = Layers3, title, description }) {
    return (
        <div className="empty-state">
            <div className="empty-icon"><Icon size={25} /></div>
            <strong>{title}</strong>
            <p>{description}</p>
        </div>
    )
}

function LiveWebcam() {
    const videoRef = useRef(null)
    const streamRef = useRef(null)
    const [status, setStatus] = useState('disconnected')
    const [error, setError] = useState('')

    async function startCamera() {
        setError('')

        if (!navigator.mediaDevices?.getUserMedia) {
            setStatus('error')
            setError('Camera access is unavailable. Open this app using http://localhost:5173 in Chrome.')
            return
        }

        try {
            setStatus('connecting')
            streamRef.current?.getTracks().forEach(track => track.stop())
            streamRef.current = null

            const stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 1280 },
                    height: { ideal: 720 }
                },
                audio: false
            })

            streamRef.current = stream

            if (videoRef.current) {
                videoRef.current.srcObject = stream
                await videoRef.current.play()
            }

            setStatus('connected')
        } catch (err) {
            setStatus('error')

            if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
                setError('Camera permission was denied. Allow camera access in your browser address bar, then try again.')
            } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
                setError('No camera was found. Connect your laptop camera or USB webcam and try again.')
            } else if (err.name === 'NotReadableError') {
                setError('The camera may be in use by another application. Close Zoom, Teams, or the Camera app and retry.')
            } else {
                setError(err.message || 'Could not start the camera. Please try again.')
            }

            streamRef.current?.getTracks().forEach(track => track.stop())
            streamRef.current = null
        }
    }

    function stopCamera() {
        streamRef.current?.getTracks().forEach(track => track.stop())
        streamRef.current = null

        if (videoRef.current) {
            videoRef.current.srcObject = null
        }

        setStatus('disconnected')
        setError('')
    }

    useEffect(() => {
        return () => {
            streamRef.current?.getTracks().forEach(track => track.stop())
            streamRef.current = null
        }
    }, [])

    return (
        <section className="panel webcam-panel">
            <div className="panel-heading">
                <div>
                    <h3>Live Webcam Feed</h3>
                    <p>Preview from your laptop camera or connected USB webcam</p>
                </div>
                <StatusPill value={
                    status === 'connected'
                        ? 'Connected'
                        : status === 'connecting'
                            ? 'Connecting'
                            : status === 'error'
                                ? 'Error'
                                : 'Disconnected'
                } />
            </div>

            <div className="webcam-screen">
                {status !== 'connected' && (
                    <div className="webcam-placeholder">
                        <Video size={36} />
                        <strong>
                            {status === 'connecting'
                                ? 'Connecting to camera...'
                                : status === 'error'
                                    ? 'Camera could not be started'
                                    : 'Camera is not running'}
                        </strong>
                        <span>Click Start Camera and allow camera permission in your browser.</span>
                    </div>
                )}

                <video
                    ref={videoRef}
                    className={`webcam-video ${status === 'connected' ? 'visible' : ''}`}
                    autoPlay
                    playsInline
                    muted
                />
            </div>

            {error && (
                <div className="webcam-error">
                    <Info size={16} />
                    <span>{error}</span>
                </div>
            )}

            <div className="webcam-actions">
                <button
                    className="button primary"
                    onClick={startCamera}
                    disabled={status === 'connected' || status === 'connecting'}
                >
                    {status === 'connecting'
                        ? <LoaderCircle className="spin" size={15} />
                        : <Play size={15} />}
                    {status === 'connecting' ? 'Connecting...' : 'Start Camera'}
                </button>

                <button
                    className="button secondary"
                    onClick={stopCamera}
                    disabled={status !== 'connected'}
                >
                    <X size={15} />
                    Stop Camera
                </button>
            </div>

            <p className="webcam-disclaimer">
                This is a local browser webcam preview. It is not a live drone camera feed
                and is not automatically streamed to the backend or AI analysis service.
            </p>
        </section>
    )
}

function VideoFrames({ videoId, onFramesLoaded }) {
    const [frames, setFrames] = useState([])
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    const loadFrames = useCallback(async () => {
        if (!videoId) {
            setFrames([])
            setLoading(false)
            return
        }

        setLoading(true)
        setError('')

        try {
            const data = await request(`/api/videos/${encodeURIComponent(videoId)}/frames`)
            const frameList = asArray(data)
            setFrames(frameList)
            onFramesLoaded?.(videoId, frameList.length)
        } catch (err) {
            setError(err.message)
            setFrames([])
        } finally {
            setLoading(false)
        }
    }, [videoId, onFramesLoaded])

    useEffect(() => {
        loadFrames()
    }, [loadFrames])

    if (loading) {
        return (
            <div className="inline-loading">
                <LoaderCircle className="spin" size={19} />
                Loading extracted frames...
            </div>
        )
    }

    if (error) {
        return (
            <div className="inline-error">
                <Info size={17} />
                <span>{error}</span>
                <button className="button small secondary" onClick={loadFrames}>Retry</button>
            </div>
        )
    }

    if (!frames.length) {
        return (
            <EmptyState
                icon={Eye}
                title="No extracted frames found"
                description="The backend returned no frames for this video. Check that frame extraction completed successfully."
            />
        )
    }

    return (
        <div className="frames-content">
            <div className="frames-summary">
                <strong>{frames.length} extracted frames</strong>
                <span>Video ID: {videoId}</span>
            </div>

            <div className="frame-grid">
                {frames.map((frame, index) => {
                    const image = getFrameImage(frame)
                    const frameNumber = getValue(frame, [
                        'frame_number',
                        'frame_index',
                        'index',
                        'sequence_number'
                    ], index + 1)
                    const timestamp = getValue(frame, [
                        'timestamp_sec',
                        'timestamp_seconds',
                        'time_seconds',
                        'timestamp',
                        'video_timestamp'
                    ], '')

                    return (
                        <article className="frame-card" key={getValue(frame, ['frame_id', 'id'], `${videoId}-${index}`)}>
                            {image ? (
                                <img
                                    className="frame-thumbnail"
                                    src={image}
                                    alt={`Extracted frame ${frameNumber}`}
                                    loading="lazy"
                                />
                            ) : (
                                <div className="frame-thumbnail frame-placeholder">
                                    <FileVideo size={30} />
                                    <span>Image preview unavailable</span>
                                </div>
                            )}
                            <div className="frame-details">
                                <strong>Frame {frameNumber}</strong>
                                {timestamp !== '' && <small>{typeof timestamp === 'number' ? `${timestamp.toFixed(2)} sec` : String(timestamp)}</small>}
                            </div>
                        </article>
                    )
                })}
            </div>
        </div>
    )
}

function App() {
    const [activePage, setActivePage] = useState('command')
    const [sidebarOpen, setSidebarOpen] = useState(false)
    const [health, setHealth] = useState(null)
    const [videos, setVideos] = useState([])
    const [telemetry, setTelemetry] = useState([])
    const [events, setEvents] = useState([])
    const [alerts, setAlerts] = useState([])
    const [loading, setLoading] = useState(true)
    const [refreshing, setRefreshing] = useState(false)
    const [error, setError] = useState('')
    const [notice, setNotice] = useState('')
    const [selectedVideo, setSelectedVideo] = useState('')
    const [frameCounts, setFrameCounts] = useState({})
    const [selectedAlert, setSelectedAlert] = useState(null)
    const [uploading, setUploading] = useState(false)
    const [analyzing, setAnalyzing] = useState(false)
    const [analysisRefresh, setAnalysisRefresh] = useState(0)
    const [qaQuestion, setQaQuestion] = useState('')
    const [qaAnswer, setQaAnswer] = useState(null)
    const [asking, setAsking] = useState(false)
    const [reviewerNote, setReviewerNote] = useState('')
    const [reviewerId, setReviewerId] = useState('security-operator-01')
    const [reviewing, setReviewing] = useState(false)
    const [severityFilter, setSeverityFilter] = useState('all')
    const [searchText, setSearchText] = useState('')
    const [uploadSettings, setUploadSettings] = useState({
        drone_id: 'sim-drone-01',
        zone: 'main_gate',
        sampling_strategy: 'fixed_interval',
        sample_interval_sec: '2',
        max_frames: '100',
    })

    const loadData = useCallback(async (quiet = false) => {
        if (quiet) setRefreshing(true)
        else setLoading(true)
        setError('')

        const results = await Promise.allSettled([
            request(API.health),
            request(API.videos),
            request(API.telemetry),
            request(API.events),
            request(API.alerts),
        ])

        const [healthResult, videosResult, telemetryResult, eventsResult, alertsResult] = results

        if (healthResult.status === 'fulfilled') setHealth(healthResult.value)
        if (videosResult.status === 'fulfilled') setVideos(asArray(videosResult.value))
        if (telemetryResult.status === 'fulfilled') setTelemetry(asArray(telemetryResult.value))
        if (eventsResult.status === 'fulfilled') setEvents(asArray(eventsResult.value))
        if (alertsResult.status === 'fulfilled') setAlerts(asArray(alertsResult.value))

        const failures = results.filter(result => result.status === 'rejected')
        if (failures.length === results.length) {
            setError('Could not connect to the backend. Check that FastAPI is running on port 8001.')
        } else if (failures.length) {
            setError('Some dashboard data could not be loaded. Check the affected backend endpoints.')
        }

        setLoading(false)
        setRefreshing(false)
    }, [])

    useEffect(() => {
        loadData()
    }, [loadData])

    const currentPage = NAVIGATION.find(item => item.id === activePage)
    const criticalCount = alerts.filter(item => ['critical', 'high'].includes(severityOf(item))).length
    const pendingCount = alerts.filter(item => {
        const status = String(getValue(item, ['review_status', 'status'], '')).toLowerCase()
        return status.includes('pending')
    }).length

    const filteredAlerts = useMemo(() => alerts.filter(item => {
        const severityMatch = severityFilter === 'all' || severityOf(item) === severityFilter
        const search = searchText.toLowerCase()
        const searchable = [
            getValue(item, ['alert_id', 'id'], ''),
            getValue(item, ['title', 'description', 'message', 'event_type'], ''),
            getValue(item, ['zone', 'location'], ''),
        ].join(' ').toLowerCase()
        return severityMatch && searchable.includes(search)
    }), [alerts, severityFilter, searchText])

    const latestTelemetry = telemetry.slice(0, 8)

    const chartTelemetry = telemetry.slice(0, 12).map((item, index) => {
        const battery = batteryValue(item)
        const signal = signalValue(item)

        return {
            name: String(getValue(item, ['recorded_at', 'timestamp', 'created_at'], `Record ${index + 1}`)).slice(11, 19) || `#${index + 1}`,
            battery: battery === 'Not available' ? null : Number(battery),
            signal: signal === 'Not available' ? null : Number(signal),
        }
    }).reverse()

    const handleFramesLoaded = useCallback((videoId, count) => {
        setFrameCounts(previous => ({ ...previous, [videoId]: count }))
    }, [])

    function selectVideoForFrames(videoId) {
        setSelectedVideo(String(videoId || ''))
        setError('')
        setNotice('')
    }

    async function handleUpload(event) {
        event.preventDefault()
        const file = event.target.elements.videoFile.files?.[0]
        if (!file) {
            setError('Choose a video file before uploading.')
            return
        }

        setUploading(true)
        setError('')
        setNotice('')
        const form = new FormData()
        form.append('file', file)
        form.append('sampling_strategy', uploadSettings.sampling_strategy)
        form.append('sample_interval_sec', uploadSettings.sample_interval_sec)
        form.append('max_frames', uploadSettings.max_frames)
        form.append('drone_id', uploadSettings.drone_id)
        form.append('zone', uploadSettings.zone)

        try {
            const result = await request('/api/videos/upload', { method: 'POST', body: form })
            const videoId = getValue(result, ['video_id', 'id'], '')
            setNotice(`Video uploaded successfully${videoId ? `: ${videoId}` : ''}.`)
            if (videoId !== '') setSelectedVideo(String(videoId))
            event.target.reset()
            await loadData(true)
        } catch (err) {
            setError(err.message)
        } finally {
            setUploading(false)
        }
    }

    async function runAnalysis(videoId, framesOnly = false) {
        if (!videoId) {
            setError('Select a video before starting analysis.')
            return
        }

        setAnalyzing(true)
        setError('')
        setNotice('')

        try {
            const result = framesOnly
                ? await request(`/api/videos/${encodeURIComponent(videoId)}/analyze-frames`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        max_frames: 100,
                        analysis_version: 'v1',
                        only_motion_significant: false,
                        overwrite_existing: false,
                    }),
                })
                : await request(`/api/videos/${encodeURIComponent(videoId)}/analyze`, { method: 'POST' })

            setNotice(
                `Analysis completed. ${getValue(
                    result,
                    ['status', 'message'],
                    `Analyzed ${getValue(result, ['succeeded_count'], 0)} frame(s) successfully.`
                )}`
            )

            // Refresh the analysis results after the backend finishes.
            setAnalysisRefresh(previous => previous + 1)
            await loadData(true)
        } catch (err) {
            setError(err.message)
        } finally {
            setAnalyzing(false)
        }
    }

    async function askVideoQuestion(event) {
        event.preventDefault()
        if (!selectedVideo) {
            setError('Select a video first.')
            return
        }
        if (qaQuestion.trim().length < 3) {
            setError('Enter a question containing at least 3 characters.')
            return
        }
        setAsking(true)
        setError('')
        setQaAnswer(null)
        try {
            const result = await request(`/api/videos/${encodeURIComponent(selectedVideo)}/ask`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question: qaQuestion.trim() }),
            })
            setQaAnswer(result)
        } catch (err) {
            setError(err.message)
        } finally {
            setAsking(false)
        }
    }

    async function reviewAlert(alert, decision) {
        const alertId = getValue(alert, ['alert_id', 'id'], '')
        if (!alertId) {
            setError('This alert does not contain an alert ID.')
            return
        }
        setReviewing(true)
        setError('')
        try {
            await request(`/api/alerts/${encodeURIComponent(alertId)}/review`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    decision,
                    reviewer_id: reviewerId.trim() || 'security-operator-01',
                    reviewer_note: reviewerNote.trim() || null,
                }),
            })
            setNotice(`Alert ${alertId} updated: ${pretty(decision)}.`)
            setSelectedAlert(null)
            setReviewerNote('')
            await loadData(true)
        } catch (err) {
            setError(err.message)
        } finally {
            setReviewing(false)
        }
    }

    function navigate(page) {
        setActivePage(page)
        setSidebarOpen(false)
        setError('')
        setNotice('')
    }

    function renderCommandCenter() {
        const recentAlerts = alerts.slice(0, 5)
        const recentVideos = videos.slice(0, 5)
        return (
            <>
                <SectionHeading eyebrow="SECURITY OVERVIEW" title="Command Center" description="Operational overview of your drone security environment." action={<button className="button secondary" onClick={() => loadData(true)}><RefreshCw size={15} /> Refresh data</button>} />
                <div className="metric-grid">
                    <MetricCard label="Registered Videos" value={videos.length} detail="Videos available in backend" icon={Video} tone="blue" />
                    <MetricCard label="Security Alerts" value={alerts.length} detail="Recorded alert entries" icon={ShieldAlert} tone="red" />
                    <MetricCard label="High Priority" value={criticalCount} detail="High and critical severity" icon={AlertTriangle} tone="amber" />
                    <MetricCard label="Pending Review" value={pendingCount} detail="Awaiting operator decision" icon={ClipboardCheck} tone="purple" />
                </div>
                <DroneMap />
                <div className="dashboard-grid">
                    <section className="panel chart-panel">
                        <div className="panel-heading"><div><h3>Fleet telemetry</h3><p>Battery and signal readings from backend records</p></div><Activity size={18} /></div>
                        {chartTelemetry.length ? (
                            <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%">
                                <AreaChart data={chartTelemetry}>
                                    <defs><linearGradient id="batteryFill" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopOpacity={0.3} /><stop offset="95%" stopOpacity={0} /></linearGradient></defs>
                                    <CartesianGrid strokeDasharray="3 3" vertical={false} />
                                    <XAxis dataKey="name" tickLine={false} axisLine={false} />
                                    <YAxis domain={[0, 100]} tickLine={false} axisLine={false} />
                                    <Tooltip />
                                    <Area type="monotone" dataKey="battery" name="Battery" stroke="#65a9ff" fill="url(#batteryFill)" strokeWidth={2} connectNulls={false} />
                                    <Area type="monotone" dataKey="signal" name="Signal" stroke="#47d6b1" fill="transparent" strokeWidth={2} connectNulls={false} />
                                </AreaChart>
                            </ResponsiveContainer></div>
                        ) : <EmptyState icon={Activity} title="No telemetry available" description="Telemetry records will appear here when the backend returns data." />}
                    </section>
                    <section className="panel">
                        <div className="panel-heading"><div><h3>System health</h3><p>Backend service status</p></div><Server size={18} /></div>
                        <div className="health-list">
                            <div><span><span className="health-dot" /> API service</span><StatusPill value={getValue(health, ['status', 'api_status'], 'Unknown')} /></div>
                            <div><span><Database size={15} /> Database</span><StatusPill value={getValue(health, ['database_status', 'mongodb_status', 'storage_mode'], 'Unknown')} /></div>
                            <div><span><Sparkles size={15} /> AI service</span><StatusPill value={getValue(health, ['gemini_status', 'ai_status'], 'Check backend')} /></div>
                        </div>
                        <div className="health-foot"><span>Last dashboard refresh</span><strong>{new Date().toLocaleTimeString()}</strong></div>
                    </section>
                    <section className="panel">
                        <div className="panel-heading"><div><h3>Recent security alerts</h3><p>Latest records returned by the API</p></div><button className="text-button" onClick={() => navigate('alerts')}>View all <ChevronRight size={14} /></button></div>
                        {recentAlerts.length ? <div className="compact-list">{recentAlerts.map((alert, index) => <button className="compact-row" key={getValue(alert, ['alert_id', 'id'], index)} onClick={() => { setSelectedAlert(alert); navigate('incidents') }}><span className={`severity-mark ${severityOf(alert)}`} /><span className="compact-main"><strong>{getValue(alert, ['title', 'description', 'message', 'event_type'], 'Security event')}</strong><small>{getValue(alert, ['zone', 'location'], 'Location unavailable')}</small></span><StatusPill value={severityOf(alert)} /></button>)}</div> : <EmptyState icon={ShieldCheck} title="No alerts recorded" description="New alerts will be listed here." />}
                    </section>
                    <section className="panel">
                        <div className="panel-heading"><div><h3>Recent video uploads</h3><p>Available recorded footage</p></div><button className="text-button" onClick={() => navigate('videos')}>Open library <ChevronRight size={14} /></button></div>
                        {recentVideos.length ? <div className="compact-list">{recentVideos.map((video, index) => <button className="compact-row" key={getValue(video, ['video_id', 'id'], index)} onClick={() => { selectVideoForFrames(getValue(video, ['video_id', 'id'], '')); navigate('videos') }}><span className="file-icon"><FileVideo size={17} /></span><span className="compact-main"><strong>{getValue(video, ['filename', 'file_name', 'name'], `Video ${index + 1}`)}</strong><small>{getValue(video, ['video_id', 'id'], 'ID unavailable')}</small></span><ChevronRight size={15} /></button>)}</div> : <EmptyState icon={Video} title="No videos found" description="Upload recorded footage to begin video intelligence." />}
                    </section>
                </div>
            </>
        )
    }

    function renderFleet() {
        return <>
            <SectionHeading eyebrow="OPERATIONS / FLEET" title="Fleet Management" description="Review drone telemetry records and reported operating status." action={<button className="button secondary" onClick={() => loadData(true)}><RefreshCw size={15} /> Refresh</button>} />
            <div className="metric-grid three">
                <MetricCard label="Telemetry Records" value={telemetry.length} detail="Records returned by API" icon={Activity} />
                <MetricCard label="Unique Drone IDs" value={new Set(telemetry.map(item => getValue(item, ['drone_id', 'vehicle_id'], '')).filter(Boolean)).size} detail="Based on telemetry data" icon={Plane} tone="purple" />
                <MetricCard label="Events Recorded" value={events.length} detail="Backend event records" icon={Radio} tone="amber" />
            </div>
            <section className="panel table-panel">
                <div className="panel-heading"><div><h3>Drone telemetry</h3><p>Latest records supplied by the backend</p></div><Signal size={18} /></div>
                {latestTelemetry.length ? <div className="table-scroll"><table><thead><tr><th>Drone</th><th>Flight mode</th><th>Battery</th><th>Altitude</th><th>Speed</th><th>Signal</th><th>Recorded</th></tr></thead><tbody>
                    {latestTelemetry.map((item, index) => {
                        const battery = batteryValue(item)
                        const signal = signalValue(item)
                        return <tr key={getValue(item, ['telemetry_id', 'id'], index)}>
                            <td><strong>{getValue(item, ['drone_id', 'vehicle_id'], `Drone ${index + 1}`)}</strong></td>
                            <td>{pretty(getValue(item, ['flight_mode', 'mode', 'status'], 'Unknown'))}</td>
                            <td>{battery === 'Not available' ? battery : `${battery}${String(battery).includes('%') ? '' : '%'}`}</td>
                            <td>{getValue(item, ['altitude', 'altitude_m'])} m</td>
                            <td>{getValue(item, ['speed', 'speed_mps'])} m/s</td>
                            <td>{signal === 'Not available' ? signal : `${signal}${String(signal).includes('%') ? '' : '%'}`}</td>
                            <td>{formatDate(getValue(item, ['recorded_at', 'timestamp', 'created_at'], ''))}</td>
                        </tr>
                    })}
                </tbody></table></div> : <EmptyState icon={Plane} title="No fleet telemetry" description="The backend has not returned any telemetry records." />}
            </section>
            <section className="panel table-panel">
                <div className="panel-heading"><div><h3>Operational events</h3><p>Events reported by the backend</p></div><Radio size={18} /></div>
                {events.length ? <div className="table-scroll"><table><thead><tr><th>Event</th><th>Location</th><th>Severity</th><th>Time</th></tr></thead><tbody>{events.slice(0, 30).map((item, index) => <tr key={getValue(item, ['event_id', 'id'], index)}><td>{getValue(item, ['event_type', 'title', 'description', 'message'], 'Event')}</td><td>{getValue(item, ['zone', 'location'], '—')}</td><td><StatusPill value={getValue(item, ['severity', 'priority'], 'Unknown')} /></td><td>{formatDate(getValue(item, ['recorded_at', 'timestamp', 'created_at'], ''))}</td></tr>)}</tbody></table></div> : <EmptyState icon={Radio} title="No events available" description="Event records will appear here when received." />}
            </section>
        </>
    }

    function renderLive() {
        return <>
            <SectionHeading eyebrow="OPERATIONS / MONITORING" title="Live Monitoring" description="Monitor your local webcam preview, latest system records, and recorded footage." />
            <LiveWebcam />
            <div className="dashboard-grid">
                <section className="panel"><div className="panel-heading"><div><h3>Recorded footage</h3><p>Choose an uploaded recording to inspect</p></div><Video size={18} /></div>
                    {videos.length ? <div className="compact-list">{videos.map((video, index) => <button className="compact-row" key={getValue(video, ['video_id', 'id'], index)} onClick={() => { selectVideoForFrames(getValue(video, ['video_id', 'id'], '')); navigate('videos') }}><span className="file-icon"><Play size={17} /></span><span className="compact-main"><strong>{getValue(video, ['filename', 'file_name', 'name'], `Video ${index + 1}`)}</strong><small>{getValue(video, ['video_id', 'id'], 'ID unavailable')}</small></span><ChevronRight size={15} /></button>)}</div> : <EmptyState icon={Video} title="No recorded footage" description="Upload a video in Video Intelligence to view it here." />}
                </section>
                <section className="panel"><div className="panel-heading"><div><h3>Latest telemetry</h3><p>Recent drone status records</p></div><Gauge size={18} /></div>
                    {latestTelemetry.length ? <div className="compact-list">{latestTelemetry.slice(0, 6).map((item, index) => <div className="compact-row static" key={index}><span className="file-icon"><Plane size={17} /></span><span className="compact-main"><strong>{getValue(item, ['drone_id', 'vehicle_id'], `Drone ${index + 1}`)}</strong><small>{pretty(getValue(item, ['flight_mode', 'mode', 'status'], 'Status unknown'))} · Battery {batteryValue(item) === 'Not available' ? 'Not available' : `${batteryValue(item)}%`}</small></span><StatusPill value={getValue(item, ['status', 'flight_mode'], 'Recorded')} /></div>)}</div> : <EmptyState icon={Gauge} title="No telemetry records" description="No drone telemetry is currently available." />}
                </section>
            </div>
        </>
    }

    function renderVideos() {
        return <>
            <SectionHeading eyebrow="INTELLIGENCE / MEDIA" title="Video Intelligence" description="Upload recorded footage, configure frame sampling, and manage video records." />
            <div className="dashboard-grid upload-grid">
                <section className="panel">
                    <div className="panel-heading"><div><h3>Upload recording</h3><p>Send a video to the processing pipeline</p></div><Upload size={18} /></div>
                    <form className="upload-form" onSubmit={handleUpload}>
                        <label className="file-drop"><input name="videoFile" type="file" accept="video/*" required /><Upload size={25} /><strong>Choose a video file</strong><span>Supported formats depend on your backend video processor</span></label>
                        <div className="form-grid">
                            <label>Drone ID<input value={uploadSettings.drone_id} onChange={e => setUploadSettings({ ...uploadSettings, drone_id: e.target.value })} /></label>
                            <label>Zone<input value={uploadSettings.zone} onChange={e => setUploadSettings({ ...uploadSettings, zone: e.target.value })} /></label>
                            <label>Sampling strategy<select value={uploadSettings.sampling_strategy} onChange={e => setUploadSettings({ ...uploadSettings, sampling_strategy: e.target.value })}><option value="fixed_interval">Fixed interval</option><option value="motion_based">Motion based</option></select></label>
                            <label>Sample interval (seconds)<input type="number" min="0.2" max="60" step="0.1" value={uploadSettings.sample_interval_sec} onChange={e => setUploadSettings({ ...uploadSettings, sample_interval_sec: e.target.value })} /></label>
                            <label>Maximum frames<input type="number" min="1" max="120" value={uploadSettings.max_frames} onChange={e => setUploadSettings({ ...uploadSettings, max_frames: e.target.value })} /></label>
                        </div>
                        <button className="button primary full" type="submit" disabled={uploading}>{uploading ? <><LoaderCircle className="spin" size={16} /> Uploading...</> : <><Upload size={16} /> Upload and process video</>}</button>
                    </form>
                </section>
                <section className="panel">
                    <div className="panel-heading"><div><h3>Processing workflow</h3><p>Video intelligence pipeline</p></div><Layers3 size={18} /></div>
                    <div className="workflow">
                        <div><span className="workflow-number">01</span><span><strong>Video upload</strong><small>Submit recorded footage and metadata</small></span><CheckCircle2 size={17} /></div>
                        <div><span className="workflow-number">02</span><span><strong>Frame extraction</strong><small>Extract frames using the selected sampling strategy</small></span><CircleDot size={17} /></div>
                        <div><span className="workflow-number">03</span><span><strong>Vision analysis</strong><small>Run Gemini vision analysis on extracted frames</small></span><Sparkles size={17} /></div>
                        <div><span className="workflow-number">04</span><span><strong>Security review</strong><small>Inspect findings and review generated alerts</small></span><ShieldCheck size={17} /></div>
                    </div>
                </section>
            </div>

            <section className="panel table-panel">
                <div className="panel-heading"><div><h3>Video library</h3><p>{videos.length} video records returned by the backend</p></div><RefreshCw size={18} /></div>

                {videos.length ? (
                    <div className="table-scroll">
                        <table>
                            <thead>
                                <tr><th>Video</th><th>Video ID</th><th>Duration</th><th>Extracted frames</th><th>Uploaded</th><th>Actions</th></tr>
                            </thead>
                            <tbody>
                                {videos.map((video, index) => {
                                    const id = String(getValue(video, ['video_id', 'id'], ''))
                                    const backendCount = extractedFrameCount(video)
                                    const count = frameCounts[id] ?? backendCount

                                    return (
                                        <tr key={id || index}>
                                            <td><strong>{getValue(video, ['filename', 'file_name', 'name'], `Video ${index + 1}`)}</strong></td>
                                            <td className="mono">{id || '—'}</td>
                                            <td>{getValue(video, ['duration_sec', 'duration', 'duration_seconds'], '—')}</td>
                                            <td><strong>{count}</strong></td>
                                            <td>{formatDate(getValue(video, ['uploaded_at', 'created_at', 'timestamp'], ''))}</td>
                                            <td>
                                                <div className="video-actions">
                                                    <button className="button small secondary" onClick={() => selectVideoForFrames(id)} disabled={!id}>
                                                        <Eye size={14} /> View Frames
                                                    </button>
                                                    <button className="button small secondary" onClick={() => { setSelectedVideo(id); navigate('analysis') }} disabled={!id}>
                                                        Analyze
                                                    </button>
                                                </div>
                                            </td>
                                        </tr>
                                    )
                                })}
                            </tbody>
                        </table>
                    </div>
                ) : <EmptyState icon={FileVideo} title="Your video library is empty" description="Upload a recording above to start processing footage." />}
            </section>

            <section className="panel table-panel">
                <div className="panel-heading">
                    <div><h3>Extracted frame viewer</h3><p>Select a video to automatically load its extracted frames.</p></div>
                    <Eye size={18} />
                </div>

                <div className="analysis-controls">
                    <label className="grow">
                        Select video
                        <select value={selectedVideo} onChange={event => selectVideoForFrames(event.target.value)}>
                            <option value="">Choose a video...</option>
                            {videos.map((video, index) => {
                                const id = String(getValue(video, ['video_id', 'id'], ''))
                                return <option key={id || index} value={id}>{getValue(video, ['filename', 'file_name', 'name'], `Video ${index + 1}`)} — {id}</option>
                            })}
                        </select>
                    </label>
                </div>

                {selectedVideo ? (
                    <VideoFrames videoId={selectedVideo} onFramesLoaded={handleFramesLoaded} />
                ) : (
                    <EmptyState icon={FileVideo} title="No video selected" description="Click View Frames beside a video, or select a video from the dropdown above." />
                )}
            </section>
        </>
    }

    function renderAnalysis() {
        return <>
            <SectionHeading eyebrow="INTELLIGENCE / AI" title="AI Analysis" description="Run Gemini vision and the video analysis workflow on recorded footage." />
            <section className="panel analysis-launch">
                <div className="panel-heading"><div><h3>Start video analysis</h3><p>Select a processed video and run an available backend analysis endpoint.</p></div><Sparkles size={19} /></div>
                <div className="analysis-controls">
                    <label className="grow">Video recording<select value={selectedVideo} onChange={e => setSelectedVideo(e.target.value)}><option value="">Select a video...</option>{videos.map((video, index) => <option key={getValue(video, ['video_id', 'id'], index)} value={getValue(video, ['video_id', 'id'], '')}>{getValue(video, ['filename', 'file_name', 'name'], `Video ${index + 1}`)} — {getValue(video, ['video_id', 'id'], '')}</option>)}</select></label>
                    <button className="button primary" disabled={analyzing || !selectedVideo} onClick={() => runAnalysis(selectedVideo, false)}>{analyzing ? <LoaderCircle className="spin" size={16} /> : <Sparkles size={16} />} Run full analysis</button>
                    <button className="button secondary" disabled={analyzing || !selectedVideo} onClick={() => runAnalysis(selectedVideo, true)}><Eye size={16} /> Analyze frames</button>
                </div>
                {selectedVideo && <div className="selected-video"><FileVideo size={17} /><span>Selected video: <strong>{selectedVideo}</strong></span></div>}
            </section>
            <section className="panel table-panel">
                <div className="panel-heading"><div><h3>Vision analysis results</h3><p>Results retrieved for the selected video</p></div><Bot size={18} /></div>
                {selectedVideo ? (
                    <AnalysisResults
                        videoId={selectedVideo}
                        refreshKey={analysisRefresh}
                    />
                ) : (
                    <EmptyState icon={Sparkles} title="Select a video to inspect" description="Choose a video above to load its AI vision findings." />
                )}
            </section>
        </>
    }

    function renderAlerts() {
        return <>
            <SectionHeading eyebrow="SECURITY / ALERT MANAGEMENT" title="Security Alerts" description="Review security alerts returned by the backend and filter by severity." action={<button className="button secondary" onClick={() => loadData(true)}><RefreshCw size={15} /> Refresh</button>} />
            <div className="metric-grid three">
                <MetricCard label="Total Alerts" value={alerts.length} detail="All retrieved alert records" icon={ShieldAlert} tone="red" />
                <MetricCard label="High / Critical" value={criticalCount} detail="Priority alerts" icon={AlertTriangle} tone="amber" />
                <MetricCard label="Pending Review" value={pendingCount} detail="Awaiting human review" icon={ClipboardCheck} tone="purple" />
            </div>
            <section className="panel table-panel">
                <div className="toolbar"><div className="search-box"><Search size={16} /><input placeholder="Search alerts..." value={searchText} onChange={e => setSearchText(e.target.value)} /></div><div className="filter-box"><Filter size={15} /><select value={severityFilter} onChange={e => setSeverityFilter(e.target.value)}><option value="all">All severities</option><option value="critical">Critical</option><option value="high">High</option><option value="medium">Medium</option><option value="low">Low</option></select></div></div>
                {filteredAlerts.length ? <div className="table-scroll"><table><thead><tr><th>Alert</th><th>Severity</th><th>Location</th><th>Review status</th><th>Created</th><th>Action</th></tr></thead><tbody>{filteredAlerts.map((alert, index) => <tr key={getValue(alert, ['alert_id', 'id'], index)}><td><strong>{getValue(alert, ['title', 'description', 'message', 'event_type'], `Alert ${index + 1}`)}</strong><small className="table-sub">{getValue(alert, ['alert_id', 'id'], '')}</small></td><td><StatusPill value={severityOf(alert)} /></td><td>{getValue(alert, ['zone', 'location'], '—')}</td><td><StatusPill value={getValue(alert, ['review_status', 'status'], 'Unknown')} /></td><td>{formatDate(getValue(alert, ['created_at', 'recorded_at', 'timestamp'], ''))}</td><td><button className="button small secondary" onClick={() => { setSelectedAlert(alert); navigate('incidents') }}>Review</button></td></tr>)}</tbody></table></div> : <EmptyState icon={ShieldCheck} title="No matching alerts" description="Try changing your filters or wait for alerts to be recorded." />}
            </section>
        </>
    }

    function renderIncidents() {
        return <>
            <SectionHeading eyebrow="SECURITY / INVESTIGATION" title="Incident Investigation" description="Inspect alert evidence and record human operator decisions." />
            <div className="dashboard-grid incident-grid">
                <section className="panel">
                    <div className="panel-heading"><div><h3>Alert records</h3><p>Select an alert to review</p></div><ClipboardCheck size={18} /></div>
                    {alerts.length ? <div className="incident-list">{alerts.map((alert, index) => <button key={getValue(alert, ['alert_id', 'id'], index)} className={`incident-item ${selectedAlert === alert ? 'selected' : ''}`} onClick={() => { setSelectedAlert(alert); setReviewerNote('') }}><span className={`severity-mark ${severityOf(alert)}`} /><span><strong>{getValue(alert, ['title', 'description', 'message', 'event_type'], `Alert ${index + 1}`)}</strong><small>{getValue(alert, ['alert_id', 'id'], '')} · {getValue(alert, ['zone', 'location'], 'Location unknown')}</small></span><ChevronRight size={16} /></button>)}</div> : <EmptyState icon={ClipboardCheck} title="No incidents to investigate" description="Alert records will appear here when available." />}
                </section>
                <section className="panel">
                    <div className="panel-heading"><div><h3>Operator review</h3><p>Human-in-the-loop alert decision</p></div><ShieldCheck size={18} /></div>
                    {selectedAlert ? <div className="review-form">
                        <div className="review-summary"><StatusPill value={severityOf(selectedAlert)} /><h4>{getValue(selectedAlert, ['title', 'description', 'message', 'event_type'], 'Security alert')}</h4><p>{getValue(selectedAlert, ['description', 'message', 'details'], 'No additional description provided by the backend.')}</p><small>Alert ID: {getValue(selectedAlert, ['alert_id', 'id'], '—')}</small></div>
                        <label>Reviewer ID<input value={reviewerId} onChange={e => setReviewerId(e.target.value)} /></label>
                        <label>Review note<textarea rows="3" maxLength="1000" value={reviewerNote} onChange={e => setReviewerNote(e.target.value)} placeholder="Add investigation notes (optional)" /></label>
                        <div className="review-actions">
                            <button className="button primary" disabled={reviewing} onClick={() => reviewAlert(selectedAlert, 'confirmed')}><CheckCircle2 size={15} /> Confirm</button>
                            <button className="button warning" disabled={reviewing} onClick={() => reviewAlert(selectedAlert, 'escalated')}><ArrowUpRight size={15} /> Escalate</button>
                            <button className="button danger-outline" disabled={reviewing} onClick={() => reviewAlert(selectedAlert, 'dismissed')}><X size={15} /> Dismiss</button>
                        </div>
                    </div> : <EmptyState icon={ClipboardCheck} title="Select an alert" description="Choose an alert from the list to see its details and review options." />}
                </section>
            </div>
        </>
    }

    function renderAssistant() {
        return <>
            <SectionHeading eyebrow="INTELLIGENCE / CONVERSATIONAL AI" title="AI Video Assistant" description="Ask questions about a processed video using the backend video question-answering agent." />
            <div className="assistant-layout">
                <section className="panel assistant-panel">
                    <div className="assistant-header"><div className="assistant-avatar"><Bot size={22} /></div><div><strong>Drone Security Assistant</strong><small><span className="health-dot" /> Video QA endpoint</small></div><StatusPill value="Ready" /></div>
                    <div className="assistant-body">
                        <div className="assistant-welcome"><Sparkles size={24} /><h3>Ask about your video evidence</h3><p>Select a recording and ask a question about observations, activity, or events captured in its frames.</p></div>
                        {qaAnswer && <div className="answer-card"><div className="answer-title"><Bot size={17} /> AI response</div><p>{getValue(qaAnswer, ['answer', 'response', 'message'], JSON.stringify(qaAnswer))}</p><div className="answer-meta">Model: {getValue(qaAnswer, ['model'], 'Backend response')}</div></div>}
                    </div>
                    <form className="assistant-compose" onSubmit={askVideoQuestion}>
                        <label>Video recording<select value={selectedVideo} onChange={e => setSelectedVideo(e.target.value)}><option value="">Select a video...</option>{videos.map((video, index) => <option key={getValue(video, ['video_id', 'id'], index)} value={getValue(video, ['video_id', 'id'], '')}>{getValue(video, ['filename', 'file_name', 'name'], `Video ${index + 1}`)}</option>)}</select></label>
                        <div className="question-input"><input value={qaQuestion} onChange={e => setQaQuestion(e.target.value)} placeholder="Ask a question about this video..." maxLength={1000} /><button className="button primary" type="submit" disabled={asking || !selectedVideo}>{asking ? <LoaderCircle className="spin" size={16} /> : <Send size={16} />}</button></div>
                        <small>Questions must contain at least 3 characters.</small>
                    </form>
                </section>
                <aside className="panel suggestion-panel"><div className="panel-heading"><div><h3>Suggested questions</h3><p>Try asking the assistant</p></div><MessageSquare size={18} /></div>{['What observations were recorded?', 'Were any suspicious activities detected?', 'Summarize the events in this video.', 'What security alerts were generated?'].map(question => <button className="suggestion" key={question} onClick={() => setQaQuestion(question)}>{question}<ChevronRight size={15} /></button>)}</aside>
            </div>
        </>
    }

    function renderAnalytics() {
        const severityCounts = ['critical', 'high', 'medium', 'low'].map(level => ({ name: pretty(level), count: alerts.filter(item => severityOf(item) === level).length }))
        return <>
            <SectionHeading eyebrow="INTELLIGENCE / REPORTING" title="Analytics & Reports" description="Summary metrics and charts calculated from retrieved backend records." action={<button className="button secondary" onClick={() => loadData(true)}><RefreshCw size={15} /> Refresh</button>} />
            <div className="metric-grid">
                <MetricCard label="Videos" value={videos.length} detail="Recorded video entries" icon={Video} />
                <MetricCard label="Alerts" value={alerts.length} detail="Retrieved alert entries" icon={ShieldAlert} tone="red" />
                <MetricCard label="Events" value={events.length} detail="Retrieved event entries" icon={Radio} tone="amber" />
                <MetricCard label="Telemetry" value={telemetry.length} detail="Retrieved telemetry records" icon={Activity} tone="purple" />
            </div>
            <div className="dashboard-grid">
                <section className="panel chart-panel"><div className="panel-heading"><div><h3>Alert severity distribution</h3><p>Counts grouped by recorded severity</p></div><BarChart3 size={18} /></div>{alerts.length ? <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><BarChart data={severityCounts}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" tickLine={false} axisLine={false} /><YAxis allowDecimals={false} tickLine={false} axisLine={false} /><Tooltip /><Bar dataKey="count" name="Alerts" fill="#6c9fe8" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div> : <EmptyState icon={BarChart3} title="No alert data" description="Charts will populate when alert records are available." />}</section>
                <section className="panel chart-panel"><div className="panel-heading"><div><h3>Telemetry readings</h3><p>Battery and signal values from retrieved records</p></div><Activity size={18} /></div>{chartTelemetry.length ? <div className="chart-wrap"><ResponsiveContainer width="100%" height="100%"><AreaChart data={chartTelemetry}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" tickLine={false} axisLine={false} /><YAxis domain={[0, 100]} tickLine={false} axisLine={false} /><Tooltip /><Area type="monotone" dataKey="battery" stroke="#65a9ff" fill="#65a9ff" fillOpacity={0.12} connectNulls={false} /><Area type="monotone" dataKey="signal" stroke="#47d6b1" fill="#47d6b1" fillOpacity={0.08} connectNulls={false} /></AreaChart></ResponsiveContainer></div> : <EmptyState icon={Activity} title="No telemetry data" description="Telemetry charts will appear when records are available." />}</section>
            </div>
            <section className="panel table-panel"><div className="panel-heading"><div><h3>Report data summary</h3><p>Current dataset counts; no synthetic records are added</p></div><Download size={18} /></div><div className="summary-list"><div><span>Videos in library</span><strong>{videos.length}</strong></div><div><span>Total security alerts</span><strong>{alerts.length}</strong></div><div><span>Critical alerts</span><strong>{severityCounts[0].count}</strong></div><div><span>High severity alerts</span><strong>{severityCounts[1].count}</strong></div><div><span>Operational events</span><strong>{events.length}</strong></div><div><span>Telemetry records</span><strong>{telemetry.length}</strong></div></div></section>
        </>
    }

    function renderSettings() {
        return <>
            <SectionHeading eyebrow="SYSTEM / CONFIGURATION" title="System Settings" description="View application connectivity and service information. Sensitive configuration values are not displayed." action={<button className="button secondary" onClick={() => loadData(true)}><RefreshCw size={15} /> Check status</button>} />
            <div className="settings-grid">
                <section className="panel"><div className="panel-heading"><div><h3>Service connectivity</h3><p>Health information returned by FastAPI</p></div><Server size={18} /></div><div className="settings-list">
                    <div><span><Cloud size={17} /> API service</span><StatusPill value={getValue(health, ['status', 'api_status'], 'Unknown')} /></div>
                    <div><span><Database size={17} /> Database / storage</span><StatusPill value={getValue(health, ['database_status', 'mongodb_status', 'storage_mode'], 'Unknown')} /></div>
                    <div><span><Sparkles size={17} /> Gemini / AI configuration</span><StatusPill value={getValue(health, ['gemini_status', 'ai_status'], 'Unknown')} /></div>
                </div></section>
                <section className="panel"><div className="panel-heading"><div><h3>Application endpoints</h3><p>Backend routes used by this dashboard</p></div><Command size={18} /></div><div className="endpoint-list">{['GET /api/health', 'GET /api/videos', 'POST /api/videos/upload', 'POST /api/videos/{id}/analyze', 'GET /api/alerts', 'POST /api/alerts/{id}/review', 'POST /api/videos/{id}/ask'].map(route => <div key={route}><code>{route}</code><CheckCircle2 size={15} /></div>)}</div></section>
            </div>
            <section className="panel"><div className="panel-heading"><div><h3>Dashboard information</h3><p>Current frontend configuration</p></div><Info size={18} /></div><div className="summary-list"><div><span>Frontend</span><strong>React + Vite</strong></div><div><span>Backend</span><strong>FastAPI · 127.0.0.1:8001</strong></div><div><span>Charts</span><strong>Recharts</strong></div><div><span>Icons</span><strong>Lucide React</strong></div><div><span>Data source</span><strong>Live API responses</strong></div></div></section>
        </>
    }

    function renderPage() {
        switch (activePage) {
            case 'command': return renderCommandCenter()
            case 'fleet': return renderFleet()
            case 'live': return renderLive()
            case 'videos': return renderVideos()
            case 'analysis': return renderAnalysis()
            case 'alerts': return renderAlerts()
            case 'incidents': return renderIncidents()
            case 'assistant': return renderAssistant()
            case 'analytics': return renderAnalytics()
            case 'settings': return renderSettings()
            default: return renderCommandCenter()
        }
    }

    return (
        <div className="app-shell">
            {sidebarOpen && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setSidebarOpen(false)} />}
            <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`}>
                <div className="brand">
                    <div className="brand-mark"><Shield size={22} /></div>
                    <div><strong>AEGIS<span> AI</span></strong><small>DRONE SECURITY PLATFORM</small></div>
                    <button className="sidebar-close" onClick={() => setSidebarOpen(false)}><X size={18} /></button>
                </div>
                <div className="workspace-label">WORKSPACE</div>
                {['Operations', 'Intelligence', 'Security', 'System'].map(group => (
                    <div className="nav-group" key={group}>
                        <div className="nav-group-label">{group}</div>
                        {NAVIGATION.filter(item => item.group === group).map(item => {
                            const Icon = item.icon
                            return <button key={item.id} className={`nav-link ${activePage === item.id ? 'active' : ''}`} onClick={() => navigate(item.id)}><Icon size={17} /><span>{item.label}</span>{item.id === 'alerts' && criticalCount > 0 && <i className="nav-count">{criticalCount}</i>}</button>
                        })}
                    </div>
                ))}
                <div className="sidebar-bottom">
                    <div className="sidebar-status"><span className="health-dot" /><span>Dashboard connected</span><span className="live-label">API</span></div>
                    <div className="operator-card"><div className="operator-avatar">SO</div><div><strong>Security Operator</strong><small>Operations workspace</small></div><ChevronDown size={15} /></div>
                </div>
            </aside>

            <main className="main-area">
                <header className="topbar">
                    <div className="topbar-left"><button className="mobile-menu" onClick={() => setSidebarOpen(true)}><Menu size={20} /></button><div className="breadcrumb">Workspace <ChevronRight size={14} /> <strong>{currentPage?.label || 'Command Center'}</strong></div></div>
                    <div className="topbar-right"><div className="system-indicator"><span className="health-dot" /> API {health ? 'CONNECTED' : 'CHECKING'}</div><button className="icon-button" title="Refresh dashboard" onClick={() => loadData(true)}><RefreshCw size={17} className={refreshing ? 'spin' : ''} /></button><div className="topbar-date"><Clock3 size={15} /> {new Date().toLocaleDateString([], { day: '2-digit', month: 'short', year: 'numeric' })}</div></div>
                </header>
                <div className="page-content">
                    {error && <div className="feedback error"><AlertTriangle size={17} /><span>{error}</span><button onClick={() => setError('')}><X size={16} /></button></div>}
                    {notice && <div className="feedback success"><CheckCircle2 size={17} /><span>{notice}</span><button onClick={() => setNotice('')}><X size={16} /></button></div>}
                    {loading ? <div className="loading-screen"><LoaderCircle className="spin" size={30} /><strong>Loading security workspace...</strong><span>Connecting to the backend services</span></div> : renderPage()}
                    <footer className="app-footer"><span>AEGIS AI · Drone Security Analyst</span><span>Operational data provided by connected backend services</span></footer>
                </div>
            </main>
        </div>
    )
}

// Converts vision result fields into readable text.
// Gemini may return detected objects as objects rather than plain strings.
function readableItem(item) {
    if (item === null || item === undefined) return ''

    if (typeof item === 'string' || typeof item === 'number') {
        return String(item)
    }

    if (typeof item === 'object') {
        const name = getValue(item, ['label', 'name', 'class_name', 'object', 'type'], '')
        const description = getValue(item, ['description', 'details'], '')
        const confidence = getValue(item, ['confidence'], '')

        let text = name !== '' ? String(name) : JSON.stringify(item)

        if (description !== '') {
            text += ` — ${description}`
        }

        if (confidence !== '') {
            const confidenceText = typeof confidence === 'number'
                ? `${Math.round(confidence * 100)}%`
                : String(confidence)
            text += ` (${confidenceText})`
        }

        return text
    }

    return String(item)
}

function AnalysisResults({ videoId, refreshKey }) {
    const [results, setResults] = useState([])
    const [loading, setLoading] = useState(true)
    const [error, setError] = useState('')

    useEffect(() => {
        let active = true

        async function loadResults() {
            if (!videoId) {
                setResults([])
                setLoading(false)
                return
            }

            setLoading(true)
            setError('')

            try {
                // Vision analysis is stored inside each extracted frame.
                const data = await request(
                    `/api/videos/${encodeURIComponent(videoId)}/frames`
                )

                const frames = asArray(data)

                const visionResults = frames
                    .map(frame => {
                        const analysis = frame?.vision_analysis

                        if (!analysis || typeof analysis !== 'object') {
                            return null
                        }

                        return {
                            ...analysis,
                            frame_id: analysis.frame_id || frame.frame_id || frame.id,
                            frame_number: analysis.frame_number
                                ?? frame.frame_number
                                ?? frame.frame_index,
                            timestamp_sec: analysis.timestamp_sec
                                ?? frame.timestamp_sec
                                ?? frame.timestamp_seconds,
                        }
                    })
                    .filter(Boolean)

                if (active) {
                    setResults(visionResults)
                }
            } catch (err) {
                if (active) {
                    setError(err.message || 'Could not load vision analysis results.')
                    setResults([])
                }
            } finally {
                if (active) {
                    setLoading(false)
                }
            }
        }

        loadResults()

        return () => {
            active = false
        }
    }, [videoId, refreshKey])

    if (loading) {
        return (
            <div className="inline-loading">
                <LoaderCircle className="spin" size={19} />
                Loading vision results...
            </div>
        )
    }

    if (error) {
        return (
            <div className="inline-error">
                <Info size={17} />
                <span>{error}</span>
            </div>
        )
    }

    if (!results.length) {
        return (
            <EmptyState
                icon={Eye}
                title="No vision results found"
                description="No extracted frames currently contain vision analysis. Select Analyze frames to run Gemini vision analysis on the video."
            />
        )
    }

    return (
        <div className="result-list">
            <div className="frames-summary">
                <strong>{results.length} analyzed frame(s)</strong>
                <span>Video ID: {videoId}</span>
            </div>

            {results.map((item, index) => {
                const objects = Array.isArray(item.detected_objects)
                    ? item.detected_objects
                    : []

                const activities = Array.isArray(item.detected_activities)
                    ? item.detected_activities
                    : Array.isArray(item.activities)
                        ? item.activities
                        : []

                const observations = Array.isArray(item.security_observations)
                    ? item.security_observations
                    : []

                const description = getValue(item, [
                    'scene_description',
                    'activity_summary',
                    'description',
                    'observation',
                    'summary',
                    'analysis',
                    'caption'
                ], 'No scene description was returned.')

                const confidence = getValue(item, [
                    'confidence',
                    'confidence_level',
                    'analysis_confidence'
                ], '')

                const uncertainty = getValue(item, [
                    'uncertainty_notes',
                    'uncertainty',
                    'limitations'
                ], '')

                return (
                    <article
                        className="result-card"
                        key={getValue(item, ['analysis_id', 'id', 'frame_id'], index)}
                    >
                        <div className="result-top">
                            <strong>
                                {item.frame_number !== undefined && item.frame_number !== null
                                    ? `Frame ${item.frame_number}`
                                    : getValue(item, ['frame_id', 'analysis_id'], `Finding ${index + 1}`)}
                            </strong>

                            <StatusPill value={getValue(
                                item,
                                ['severity', 'risk_level', 'status'],
                                'Analyzed'
                            )} />
                        </div>

                        <p>{readableItem(description)}</p>

                        {objects.length > 0 && (
                            <div className="result-detail">
                                <strong>Detected objects</strong>
                                <ul>
                                    {objects.map((object, objectIndex) => (
                                        <li key={objectIndex}>{readableItem(object)}</li>
                                    ))}
                                </ul>
                            </div>
                        )}

                        {activities.length > 0 && (
                            <div className="result-detail">
                                <strong>Detected activities</strong>
                                <ul>
                                    {activities.map((activity, activityIndex) => (
                                        <li key={activityIndex}>{readableItem(activity)}</li>
                                    ))}
                                </ul>
                            </div>
                        )}

                        {observations.length > 0 && (
                            <div className="result-detail">
                                <strong>Security observations</strong>
                                <ul>
                                    {observations.map((observation, observationIndex) => (
                                        <li key={observationIndex}>{readableItem(observation)}</li>
                                    ))}
                                </ul>
                            </div>
                        )}

                        {confidence !== '' && (
                            <div className="result-detail">
                                <strong>Confidence:</strong> {readableItem(confidence)}
                            </div>
                        )}

                        {uncertainty !== '' && (
                            <div className="result-detail">
                                <strong>Uncertainty notes:</strong> {readableItem(uncertainty)}
                            </div>
                        )}

                        <small>
                            {formatDate(getValue(
                                item,
                                ['created_at', 'analyzed_at', 'timestamp'],
                                ''
                            ))}
                            {item.frame_id ? ` · Frame ID: ${item.frame_id}` : ''}
                            {item.analysis_id ? ` · Analysis ID: ${item.analysis_id}` : ''}
                        </small>
                    </article>
                )
            })}
        </div>
    )
}

export default App