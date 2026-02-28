import "../styles/pages/History.css";
import { useEffect, useState } from "react";
import Loader from "../components/Loader";
import { api } from "../services/api";

interface Order {
  id: string;
  totalAmount: number;
  status: string;
}

export default function History() {
  const [orders, setOrders] = useState<Order[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api.getOrders().then(setOrders).finally(() => setLoading(false));
  }, []);

  if (loading) return <Loader label="Loading orders" />;

  return (
    <div className="space-y-6">
      <h1 className="font-display text-2xl">Order History</h1>
      <div className="card p-6">
        {orders.length === 0 ? (
          <p className="text-slate-500">No orders yet.</p>
        ) : (
          <div className="space-y-3">
            {orders.map((order) => (
              <div key={order.id} className="flex items-center justify-between border-b border-slate-100 pb-3">
                <div>
                  <p className="text-sm text-slate-400">Order</p>
                  <p className="font-medium">{order.id}</p>
                </div>
                <div className="text-right">
                  <p className="text-sm text-slate-500">{order.status}</p>
                  <p className="font-semibold">${order.totalAmount.toFixed(2)}</p>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

