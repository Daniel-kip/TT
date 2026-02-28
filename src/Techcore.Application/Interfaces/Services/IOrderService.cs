using Techcore.Application.Models;

namespace Techcore.Application.Interfaces.Services;

public interface IOrderService
{
    Task<IReadOnlyList<OrderDto>> GetHistoryAsync(string userId, CancellationToken ct = default);
    Task<OrderDto> CheckoutAsync(string userId, CancellationToken ct = default);
}
