import type { ReactNode } from 'react';

interface PanelCardProps {
  children: ReactNode;
  className?: string;
  tone?: 'light' | 'muted' | 'dark' | 'purple';
}

export function PanelCard({
  children,
  className = '',
  tone = 'light',
}: PanelCardProps) {
  const toneClass =
    tone === 'dark'
      ? 'bg-[#0A111D] border-[#1E2B3E] text-slate-100'
      : tone === 'muted'
      ? 'bg-[#F0F4F8] border-[#DCE3EC] text-[#0B1526]'
      : tone === 'purple'
      ? 'bg-[#FFFFFF] border-[#C4B5FD] text-[#0B1526]'
      : 'bg-[#FFFFFF] border-[#DCE3EC] text-[#0B1526]';

  return (
    <div className={`border rounded-md shadow-[0_1px_2px_rgba(11,21,38,0.04)] ${toneClass} ${className}`}>
      {children}
    </div>
  );
}

interface SectionHeadingProps {
  eyebrow?: string;
  title: string;
  description?: string;
  action?: ReactNode;
  className?: string;
}

export function SectionHeading({
  eyebrow,
  title,
  description,
  action,
  className = '',
}: SectionHeadingProps) {
  return (
    <div className={`flex flex-wrap items-start justify-between gap-4 ${className}`}>
      <div className="space-y-1 max-w-2xl">
        {eyebrow && (
          <div className="font-mono-tabular text-[11px] uppercase tracking-[0.14em] text-[#0284C7] font-medium">
            {eyebrow}
          </div>
        )}
        <h2 className="font-display text-lg font-semibold tracking-tight text-[#0B1526]">
          {title}
        </h2>
        {description && (
          <p className="text-sm text-[#475569] leading-relaxed">{description}</p>
        )}
      </div>
      {action && <div className="flex flex-wrap items-center gap-2 shrink-0">{action}</div>}
    </div>
  );
}

export type BadgeTone = 'safe' | 'caution' | 'unsafe' | 'optimal' | 'info' | 'neutral';

export function StatusBadge({
  children,
  tone = 'neutral',
  className = '',
}: {
  children: ReactNode;
  tone?: BadgeTone;
  className?: string;
}) {
  const styles: Record<BadgeTone, string> = {
    safe: 'bg-[#ECFDF5] border-[#A7F3D0] text-[#047857]',
    caution: 'bg-[#FFFBEB] border-[#FDE68A] text-[#B45309]',
    unsafe: 'bg-[#FEF2F2] border-[#FECACA] text-[#B91C1C]',
    optimal: 'bg-[#F5F3FF] border-[#DDD6FE] text-[#6D28D9]',
    info: 'bg-[#F0F9FF] border-[#BAE6FD] text-[#0369A1]',
    neutral: 'bg-[#F1F5F9] border-[#CBD5E1] text-[#334155]',
  };
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 border rounded font-mono-tabular text-[11px] font-medium whitespace-nowrap ${styles[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

interface MetricTileProps {
  label: string;
  value: string;
  sublabel?: string;
  accent?: 'navy' | 'blue' | 'safe' | 'purple' | 'amber' | 'danger';
  className?: string;
}

export function MetricTile({
  label,
  value,
  sublabel,
  accent = 'navy',
  className = '',
}: MetricTileProps) {
  const valueColors: Record<NonNullable<MetricTileProps['accent']>, string> = {
    navy: 'text-[#0B1526]',
    blue: 'text-[#0369A1]',
    safe: 'text-[#047857]',
    purple: 'text-[#6D28D9]',
    amber: 'text-[#B45309]',
    danger: 'text-[#B91C1C]',
  };

  return (
    <div
      className={`border border-[#DCE3EC] bg-[#F8FAFC] rounded-md px-3.5 py-3 space-y-1 ${className}`}
    >
      <div className="text-[11px] font-medium text-[#64748B]">{label}</div>
      <div className={`font-mono-tabular text-[15px] font-semibold tracking-tight whitespace-nowrap ${valueColors[accent]}`}>
        {value}
      </div>
      {sublabel && (
        <div className="font-mono-tabular text-[11px] text-[#64748B] leading-snug">
          {sublabel}
        </div>
      )}
    </div>
  );
}
