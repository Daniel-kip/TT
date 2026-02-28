export default function Loader({ label }: { label?: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-10">
      <div className="loader" />
      <p className="text-sm text-slate-500">{label || "Loading..."}</p>
    </div>
  );
}
