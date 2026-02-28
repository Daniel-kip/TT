using Techcore.Core.Entities;

namespace Techcore.Application.Interfaces.Repositories;

public interface ICartRepository
{
    Task<Cart> GetByUserIdAsync(string userId, CancellationToken ct = default);
    Task AddItemAsync(string userId, Guid productId, int quantity, CancellationToken ct = default);
    Task RemoveItemAsync(string userId, Guid productId, CancellationToken ct = default);
    Task ClearAsync(string userId, CancellationToken ct = default);
}
