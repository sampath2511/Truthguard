interface SpinnerProps {
  label?: string;
}

export function Spinner({ label = "Loading..." }: SpinnerProps) {
  return (
    <div className="tg-spinner-wrap" role="status" aria-live="polite">
      <span className="tg-spinner" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}
