using MongoDB.Driver;
using Techcore.Application.Interfaces.Repositories;
using Techcore.Core.Entities;
using Techcore.Core.Enums;

namespace Techcore.Infrastructure.Persistence;

public sealed class OrderRepository : IOrderRepository
{
    private readonly IMongoCollection<Order> _orders;
    private readonly IMongoCollection<Cart> _carts;
    private readonly IMongoCollection<Product> _products;

    public OrderRepository(IMongoDatabase database)
    {
        _orders = database.GetCollection<Order>("orders");
        _carts = database.GetCollection<Cart>("carts");
        _products = database.GetCollection<Product>("products");
    }

    public async Task<IReadOnlyList<Order>> GetByUserIdAsync(string userId, CancellationToken ct = default)
    {
        var orders = await _orders.Find(x => x.UserId == userId)
            .SortByDescending(x => x.CreatedAtUtc)
            .ToListAsync(ct);

        await PopulateProductsAsync(orders, ct);
        return orders;
    }

    public async Task<Order> CreateAsync(string userId, CancellationToken ct = default)
    {
        var cart = await _carts.Find(x => x.UserId == userId).FirstOrDefaultAsync(ct);
        if (cart is null || cart.Items.Count == 0)
        {
            throw new InvalidOperationException("Cart is empty.");
        }

        var productIds = cart.Items.Select(x => x.ProductId).Distinct().ToList();
        var products = await _products.Find(x => productIds.Contains(x.Id)).ToListAsync(ct);
        var productMap = products.ToDictionary(x => x.Id, x => x);

        var order = new Order
        {
            UserId = userId,
            Status = OrderStatus.Pending,
            Items = cart.Items.Select(item =>
            {
                var price = productMap.TryGetValue(item.ProductId, out var product) ? product.Price : 0m;
                return new OrderItem
                {
                    ProductId = item.ProductId,
                    Quantity = item.Quantity,
                    UnitPrice = price,
                    Product = product
                };
            }).ToList()
        };

        order.TotalAmount = order.Items.Sum(x => x.LineTotal);

        await _orders.InsertOneAsync(order, cancellationToken: ct);

        cart.Items.Clear();
        await _carts.ReplaceOneAsync(x => x.Id == cart.Id, cart, cancellationToken: ct);

        return order;
    }

    private async Task PopulateProductsAsync(List<Order> orders, CancellationToken ct)
    {
        var productIds = orders.SelectMany(x => x.Items.Select(i => i.ProductId)).Distinct().ToList();
        if (productIds.Count == 0)
        {
            return;
        }

        var products = await _products.Find(x => productIds.Contains(x.Id)).ToListAsync(ct);
        var map = products.ToDictionary(x => x.Id, x => x);
        foreach (var order in orders)
        {
            foreach (var item in order.Items)
            {
                if (map.TryGetValue(item.ProductId, out var product))
                {
                    item.Product = product;
                }
            }
        }
    }
}
