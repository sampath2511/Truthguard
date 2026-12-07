interface EmptyStateProps {
  title: string;
  description?: string;
}

export function EmptyState({ title, description }: EmptyStateProps) {
  return (
    <div className="tg-empty-state">
      <p className="tg-empty-title">{title}</p>
      {description ? <p className="tg-empty-desc">{description}</p> : null}
    </div>
  );
}
