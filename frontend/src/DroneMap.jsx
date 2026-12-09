import { useEffect, useMemo, useState } from 'react'
import { Circle, MapContainer, Marker, Polygon, Polyline, Popup, TileLayer, useMap } from 'react-leaflet'
import L from 'leaflet'
import { Pause, Play, RotateCcw, Route, ShieldCheck } from 'lucide-react'
import 'leaflet/dist/leaflet.css'
import './DroneMap.css'

// Demonstration coordinates only. This component is not connected to drone GPS.
const PATROL_ROUTE = [
    [37.77490, -122.41940],
    [37.77555, -122.41855],
    [37.77615, -122.41915],
    [37.77565, -122.42005],
    [37.77490, -122.41940],
]

const GEOFENCE = [
    [37.77455, -122.42035],
    [37.77645, -122.42035],
    [37.77655, -122.41820],
    [37.77450, -122.41810],
]

function MapResizeHandler() {
    const map = useMap()
    useEffect(() => {
        const timer = window.setTimeout(() => map.invalidateSize(), 100)
        return () => window.clearTimeout(timer)
    }, [map])
    return null
}

const droneIcon = L.divIcon({
    className: 'aegis-drone-marker-wrap',
    html: '<div class="aegis-drone-marker"><span>✦</span></div>',
    iconSize: [38, 38],
    iconAnchor: [19, 19],
})

export default function DroneMap() {
    const [step, setStep] = useState(0)
    const [running, setRunning] = useState(true)
    const [speed, setSpeed] = useState(1)
    const routeLength = PATROL_ROUTE.length
    const position = PATROL_ROUTE[step % routeLength]
    const trail = useMemo(() => {
        const count = Math.min(step + 1, routeLength)
        return [...PATROL_ROUTE.slice(0, count), ...(step >= routeLength ? [position] : [])]
    }, [step, position, routeLength])

    useEffect(() => {
        if (!running) return undefined
        const timer = window.setInterval(() => setStep(value => value + 1), 1100 / speed)
        return () => window.clearInterval(timer)
    }, [running, speed])

    function resetSimulation() {
        setStep(0)
        setRunning(false)
    }

    return (
        <section className="panel drone-map-panel">
            <div className="panel-heading drone-map-heading">
                <div>
                    <h3>Simulated Drone Patrol Map</h3>
                    <p>Illustrative route, movement trail, and geofence boundary</p>
                </div>
                <span className="drone-simulation-badge"><span /> SIMULATION</span>
            </div>

            <div className="drone-map-layout">
                <div className="drone-map-canvas">
                    <MapContainer center={PATROL_ROUTE[0]} zoom={17} scrollWheelZoom={true}>
                        <MapResizeHandler />
                        <TileLayer
                            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
                        />
                        <Polygon positions={GEOFENCE} pathOptions={{ color: '#e9a94f', weight: 2, dashArray: '7 7', fillColor: '#e9a94f', fillOpacity: 0.08 }}>
                            <Popup>Demo geofence boundary — simulated only</Popup>
                        </Polygon>
                        <Polyline positions={PATROL_ROUTE} pathOptions={{ color: '#62aaff', weight: 4, opacity: 0.8, dashArray: '8 8' }} />
                        {trail.length > 1 && <Polyline positions={trail} pathOptions={{ color: '#36d9e8', weight: 4 }} />}
                        <Circle center={position} radius={18} pathOptions={{ color: '#36d9e8', weight: 1, fillColor: '#36d9e8', fillOpacity: 0.12 }} />
                        <Marker position={position} icon={droneIcon}>
                            <Popup><strong>AEGIS Demo Drone</strong><br />Simulated patrol position<br />Not live GPS</Popup>
                        </Marker>
                    </MapContainer>
                    <div className="drone-map-legend">
                        <span><i className="legend-route" /> Planned route</span>
                        <span><i className="legend-trail" /> Travelled trail</span>
                        <span><i className="legend-geofence" /> Geofence</span>
                    </div>
                </div>

                <aside className="drone-map-side">
                    <div className="drone-map-status"><span className="drone-status-icon"><Route size={18} /></span><div><small>MISSION STATUS</small><strong>{running ? 'Patrol in progress' : step === 0 ? 'Patrol paused' : 'Patrol paused'}</strong></div></div>
                    <div className="drone-map-stat"><span>Drone ID</span><strong>SIM-DRONE-01</strong></div>
                    <div className="drone-map-stat"><span>Route progress</span><strong>{Math.min(100, Math.round((step % routeLength) / (routeLength - 1) * 100))}%</strong></div>
                    <div className="drone-map-stat"><span>Simulation step</span><strong>{step}</strong></div>
                    <div className="drone-map-stat"><span>Geofence</span><strong className="geofence-ok"><ShieldCheck size={14} /> Active (demo)</strong></div>
                    <div className="drone-map-controls">
                        <button className="button primary" onClick={() => setRunning(value => !value)}>{running ? <Pause size={15} /> : <Play size={15} />}{running ? 'Pause' : 'Resume'}</button>
                        <button className="button secondary" onClick={resetSimulation}><RotateCcw size={15} /> Reset</button>
                    </div>
                    <label className="drone-speed-control">Simulation speed
                        <select value={speed} onChange={event => setSpeed(Number(event.target.value))}>
                            <option value={0.5}>0.5× Slow</option>
                            <option value={1}>1× Normal</option>
                            <option value={2}>2× Fast</option>
                        </select>
                    </label>
                    <p className="drone-map-disclaimer">This is a visual simulation using example map coordinates. It does not represent the real-time position of a physical drone and does not send commands to a drone.</p>
                </aside>
            </div>
        </section>
    )
}
