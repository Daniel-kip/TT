namespace Techcore.Infrastructure.Identity;

public interface IUserStore
{
    Task<ApplicationUser?> FindByEmailAsync(string email, CancellationToken ct = default);
    Task<ApplicationUser?> FindByIdAsync(string id, CancellationToken ct = default);
    Task<ApplicationUser> CreateAsync(string email, string password, IEnumerable<string> roles, CancellationToken ct = default);
    Task<bool> CheckPasswordAsync(ApplicationUser user, string password, CancellationToken ct = default);
    Task<IReadOnlyList<string>> GetRolesAsync(ApplicationUser user, CancellationToken ct = default);
    Task AddRoleAsync(ApplicationUser user, string role, CancellationToken ct = default);
}
