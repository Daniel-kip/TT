import "../styles/pages/Dashboard.css";
export default function Dashboard() {
  return (
    <div className="space-y-6">
      <div className="card p-6">
        <h1 className="font-display text-2xl">TechCore Marketplace</h1>
        <p className="mt-2 text-slate-600">
          Welcome back. Browse premium technology products, track orders, and manage your cart.
        </p>
      </div>
      <div className="grid gap-4 md:grid-cols-3">
        {[
          { label: "Secure Auth", value: "JWT + Identity" },
          { label: "Marketplace", value: "Products, Cart, Checkout" },
          { label: "Themes", value: "Light / Ultra Dark" }
        ].map((item) => (
          <div key={item.label} className="card p-5">
            <p className="text-xs uppercase text-slate-400">{item.label}</p>
            <p className="mt-2 text-lg font-semibold">{item.value}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

