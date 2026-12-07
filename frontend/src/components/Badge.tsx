type BadgeVariant = "green" | "amber" | "blue" | "red" | "neutral";

interface BadgeProps {
  label: string;
  variant?: BadgeVariant;
}

export function Badge({ label, variant = "neutral" }: BadgeProps) {
  return <span className={`tg-badge tg-badge-${variant}`}>{label}</span>;
}
