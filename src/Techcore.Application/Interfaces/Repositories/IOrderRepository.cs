using Techcore.Core.Entities;

namespace Techcore.Application.Interfaces.Repositories;

public interface IOrderRepository
{
    Task<IReadOnlyList<Order>> GetByUserIdAsync(string userId, CancellationToken ct = default);
    Task<Order> CreateAsync(string userId, CancellationToken ct = default);
}
