interface ErrorBoxProps {
  message: string;
}

export function ErrorBox({ message }: ErrorBoxProps) {
  return (
    <div className="tg-error-box" role="alert">
      <strong>Error:</strong> {message}
    </div>
  );
}
