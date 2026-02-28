import { useEffect, useState } from "react";
import { Route, Routes, useLocation, useNavigate } from "react-router-dom";
import AppLayout from "./components/AppLayout";
import Loader from "./components/Loader";
import About from "./pages/About";
import Cart from "./pages/Cart";
import Contact from "./pages/Contact";
import Dashboard from "./pages/Dashboard";
import History from "./pages/History";
import Login from "./pages/Login";
import Marketplace from "./pages/Marketplace";
import Register from "./pages/Register";
import Logout from "./pages/Logout";

const AUTH_ROUTES = ["/login", "/register"];

export default function App() {
  const [loading, setLoading] = useState(false);
  const location = useLocation();
  const navigate = useNavigate();
  const isAuthRoute = AUTH_ROUTES.includes(location.pathname);

  useEffect(() => {
    setLoading(true);
    const timer = setTimeout(() => setLoading(false), 450);
    return () => clearTimeout(timer);
  }, [location.pathname]);

  useEffect(() => {
    const token = localStorage.getItem("token");
    if (!token && !AUTH_ROUTES.includes(location.pathname)) {
      navigate("/login");
    }
  }, [location.pathname, navigate]);

  const routes = (
    <Routes>
      <Route path="/" element={<Dashboard />} />
      <Route path="/market" element={<Marketplace />} />
      <Route path="/history" element={<History />} />
      <Route path="/about" element={<About />} />
      <Route path="/contact" element={<Contact />} />
      <Route path="/cart" element={<Cart />} />
      <Route path="/login" element={<Login />} />
      <Route path="/register" element={<Register />} />
      <Route path="/logout" element={<Logout />} />
    </Routes>
  );

  if (loading) {
    return <Loader label="Loading view" />;
  }

  return isAuthRoute ? routes : <AppLayout>{routes}</AppLayout>;
}
