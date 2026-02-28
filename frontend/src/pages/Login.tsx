import "../styles/pages/Login.css";
import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import Loader from "../components/Loader";
import { api } from "../services/api";

export default function Login() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const navigate = useNavigate();

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const result = await api.login(email, password);
      localStorage.setItem("token", result.token);
      navigate("/");
    } catch (err: any) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="mx-auto max-w-md">
      <form onSubmit={handleSubmit} className="card space-y-4 p-6">
        <h1 className="font-display text-2xl">Login</h1>
        {error && <p className="text-sm text-rose-500">{error}</p>}
        <div>
          <label className="text-sm text-slate-500">Email</label>
          <input
            type="email"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
          />
        </div>
        <div>
          <label className="text-sm text-slate-500">Password</label>
          <input
            type="password"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="mt-1 w-full rounded-lg border border-slate-200 px-3 py-2"
          />
        </div>
        <button
          disabled={submitting}
          className="w-full rounded-xl bg-slate-900 px-4 py-2 text-white disabled:opacity-70"
        >
          {submitting ? "Signing in..." : "Sign in"}
        </button>
        {submitting && <Loader label="Authenticating" />}
        <p className="text-center text-sm text-slate-500">
          New here? <Link className="font-medium text-slate-900" to="/register">Create an account</Link>
        </p>
      </form>
    </div>
  );
}

