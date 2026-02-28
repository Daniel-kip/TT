using Techcore.Application.Interfaces.Repositories;
using Techcore.Application.Interfaces.Services;
using Techcore.Application.Models;

namespace Techcore.Application.Services;

public sealed class OrderService : IOrderService
{
    private readonly IOrderRepository _orders;

    public OrderService(IOrderRepository orders)
    {
        _orders = orders;
    }

    public async Task<IReadOnlyList<OrderDto>> GetHistoryAsync(string userId, CancellationToken ct = default)
    {
        var orders = await _orders.GetByUserIdAsync(userId, ct);
        return orders.Select(Map).ToList();
    }

    public async Task<OrderDto> CheckoutAsync(string userId, CancellationToken ct = default)
    {
        var order = await _orders.CreateAsync(userId, ct);
        return Map(order);
    }

    private static OrderDto Map(Techcore.Core.Entities.Order order)
    {
        return new OrderDto
        {
            Id = order.Id,
            UserId = order.UserId,
            Status = order.Status,
            TotalAmount = order.TotalAmount,
            Items = order.Items.Select(item => new OrderItemDto
            {
                ProductId = item.ProductId,
                ProductName = item.Product?.Name ?? string.Empty,
                Quantity = item.Quantity,
                UnitPrice = item.UnitPrice
            }).ToList()
        };
    }
}
