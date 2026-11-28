const POLICY_KEYS = ['sac', 'ppo', 'rule']
const POLICY_LABELS = { sac: 'SAC', ppo: 'PPO', rule: 'Rule' }

export default function TopBar({
  scenarios,
  scenarioKey,
  policyKey,
  onScenarioChange,
  onPolicyChange,
}) {
  if (!scenarios) return null

  const currentScenario = scenarios[scenarioKey]
  const policies = currentScenario?.policies ?? {}
  const ruleCost = policies.rule?.summary?.daily_cost ?? null
  const activeCost = policies[policyKey]?.summary?.daily_cost

  const diff = activeCost !== undefined && ruleCost !== null && policyKey !== 'rule'
    ? ruleCost - activeCost
    : null

  return (
    <div className="topbar">
      {/* Title */}
      <span className="topbar-title">Microgrid Desa-01</span>

      <div className="topbar-divider" />

      {/* Scenario picker */}
      <select
        className="scenario-select"
        value={scenarioKey}
        onChange={e => onScenarioChange(e.target.value)}
      >
        {Object.entries(scenarios).map(([k, v]) => (
          <option key={k} value={k}>{v.label}</option>
        ))}
      </select>

      <div className="topbar-divider" />

      {/* Policy segmented control */}
      <div className="seg-control">
        {POLICY_KEYS.filter(k => policies[k]).map(k => {
          const cost = policies[k]?.summary?.daily_cost
          return (
            <button
              key={k}
              className={`seg-btn${policyKey === k ? ' active' : ''}`}
              onClick={() => onPolicyChange(k)}
            >
              {POLICY_LABELS[k]}
              {cost !== undefined && (
                <span className="cost-sub">{cost.toFixed(1)} kRp</span>
              )}
            </button>
          )
        })}
      </div>

      {/* Savings badge */}
      {diff !== null && (
        <span className={`savings-pill${diff < 0 ? ' neg' : ''}`}>
          {diff >= 0 ? '▼' : '▲'} {Math.abs(diff).toFixed(1)} kRp
        </span>
      )}
    </div>
  )
}
