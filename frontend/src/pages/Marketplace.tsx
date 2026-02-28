import "../styles/pages/Marketplace.css";
import { useEffect, useState } from "react";
import Loader from "../components/Loader";
import { api } from "../services/api";

interface Product {
  id: string;
  name: string;
  description?: string;
  price: number;
  categoryName?: string;
}

export default function Marketplace() {
  const [items, setItems] = useState<Product[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getProducts()
      .then((data) => setItems(data))
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <Loader label="Loading products" />;

  if (error) {
    return (
      <div className="card p-6 text-rose-500">
        {error}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="font-display text-2xl">Marketplace</h1>
        <span className="text-sm text-slate-500">{items.length} products</span>
      </div>
      <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
        {items.map((product) => (
          <div key={product.id} className="card p-5">
            <p className="text-xs uppercase text-slate-400">{product.categoryName || "Technology"}</p>
            <h3 className="mt-2 text-lg font-semibold">{product.name}</h3>
            <p className="mt-2 text-sm text-slate-600">{product.description || ""}</p>
            <div className="mt-4 flex items-center justify-between">
              <span className="text-lg font-semibold">${product.price.toFixed(2)}</span>
              <button
                onClick={() => api.addToCart(product.id, 1)}
                className="rounded-xl bg-slate-900 px-4 py-2 text-sm font-medium text-white"
              >
                Add to cart
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

