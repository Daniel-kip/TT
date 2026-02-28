import "../styles/pages/Cart.css";
import { useEffect, useState } from "react";
import Loader from "../components/Loader";
import { api } from "../services/api";

interface CartItem {
  productId: string;
  productName: string;
  quantity: number;
  unitPrice: number;
}

export default function Cart() {
  const [items, setItems] = useState<CartItem[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);

  const load = () => {
    setLoading(true);
    api
      .getCart()
      .then((data) => {
        setItems(data.items || []);
        setTotal(data.total || 0);
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, []);

  if (loading) return <Loader label="Loading cart" />;

  return (
    <div className="space-y-6">
      <h1 className="font-display text-2xl">Cart</h1>
      <div className="card p-6">
        {items.length === 0 ? (
          <p className="text-slate-500">Your cart is empty.</p>
        ) : (
          <div className="space-y-4">
            {items.map((item) => (
              <div key={item.productId} className="flex items-center justify-between">
                <div>
                  <p className="font-medium">{item.productName}</p>
                  <p className="text-sm text-slate-500">Qty {item.quantity}</p>
                </div>
                <span className="font-semibold">${(item.unitPrice * item.quantity).toFixed(2)}</span>
              </div>
            ))}
            <div className="flex items-center justify-between border-t border-slate-200 pt-4">
              <span className="text-slate-500">Total</span>
              <span className="text-lg font-semibold">${total.toFixed(2)}</span>
            </div>
            <button
              onClick={() => api.checkout().then(load)}
              className="w-full rounded-xl bg-slate-900 px-4 py-3 text-sm font-medium text-white"
            >
              Checkout
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

