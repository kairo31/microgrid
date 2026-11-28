import { Component } from 'react'

export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props)
    this.state = { error: null, info: null }
  }
  componentDidCatch(error, info) {
    this.setState({ error, info })
  }
  render() {
    if (this.state.error) {
      return (
        <div style={{
          position: 'fixed', inset: 0, background: '#0a0f1e',
          display: 'flex', flexDirection: 'column', alignItems: 'center',
          justifyContent: 'center', padding: 32, fontFamily: 'monospace',
          color: '#ef4444', zIndex: 9999,
        }}>
          <div style={{ fontSize: 20, marginBottom: 16 }}>💥 Runtime Error</div>
          <div style={{
            background: '#1e293b', borderRadius: 8, padding: 16,
            maxWidth: 800, width: '100%', fontSize: 12,
            color: '#fca5a5', whiteSpace: 'pre-wrap', overflowY: 'auto',
            maxHeight: '60vh', border: '1px solid #ef4444',
          }}>
            {this.state.error?.toString()}
            {'\n\n--- Component Stack ---\n'}
            {this.state.info?.componentStack}
          </div>
          <button
            onClick={() => this.setState({ error: null, info: null })}
            style={{
              marginTop: 16, padding: '8px 20px', background: '#374151',
              border: '1px solid #6b7280', color: '#e2e8f0', borderRadius: 6,
              cursor: 'pointer', fontSize: 13,
            }}
          >
            Retry
          </button>
        </div>
      )
    }
    return this.props.children
  }
}
