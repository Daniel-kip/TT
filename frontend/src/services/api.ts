const API_BASE = import.meta.env.VITE_API_URL || "https://localhost:7104";

export function getToken(): string | null {
  return localStorage.getItem("token");
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = getToken();
  const headers = new Headers(options.headers || {});
  headers.set("Content-Type", "application/json");
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || "Request failed");
  }
  return res.json();
}

export const api = {
  async login(email: string, password: string) {
    return request<{ token: string; expiresAtUtc: string }>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password })
    });
  },
  async register(email: string, password: string) {
    return request<{ token: string; expiresAtUtc: string }>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, password })
    });
  },
  async getProducts() {
    return request<Array<{ id: string; name: string; description?: string; price: number; categoryName?: string }>>(
      "/api/products"
    );
  },
  async getCategories() {
    return request<Array<{ id: string; name: string }>>("/api/categories");
  },
  async getCart() {
    return request<{ items: Array<{ productId: string; productName: string; quantity: number; unitPrice: number }>; total: number }>(
      "/api/cart"
    );
  },
  async addToCart(productId: string, quantity = 1) {
    return request("/api/cart/items", {
      method: "POST",
      body: JSON.stringify({ productId, quantity })
    });
  },
  async checkout() {
    return request("/api/orders/checkout", { method: "POST" });
  },
  async getOrders() {
    return request<Array<{ id: string; totalAmount: number; status: string }>>("/api/orders");
  }
};
