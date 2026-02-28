using Techcore.Application.Models;

namespace Techcore.Application.Interfaces.Services;

public interface ICartService
{
    Task<CartDto> GetAsync(string userId, CancellationToken ct = default);
    Task<CartDto> AddItemAsync(string userId, AddCartItemRequest request, CancellationToken ct = default);
    Task<CartDto> RemoveItemAsync(string userId, Guid productId, CancellationToken ct = default);
    Task ClearAsync(string userId, CancellationToken ct = default);
}
