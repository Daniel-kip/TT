using Microsoft.AspNetCore.Identity;
using MongoDB.Driver;

namespace Techcore.Infrastructure.Identity;

public sealed class MongoUserStore : IUserStore
{
    private static bool _indexesCreated;
    private static readonly object IndexLock = new();

    private readonly IMongoCollection<ApplicationUser> _users;
    private readonly IPasswordHasher<ApplicationUser> _hasher;

    public MongoUserStore(IMongoDatabase database, IPasswordHasher<ApplicationUser> hasher)
    {
        _users = database.GetCollection<ApplicationUser>("users");
        _hasher = hasher;
        EnsureIndexes();
    }

    public async Task<ApplicationUser?> FindByEmailAsync(string email, CancellationToken ct = default)
    {
        var normalized = NormalizeEmail(email);
        return await _users.Find(x => x.EmailNormalized == normalized).FirstOrDefaultAsync(ct);
    }

    public async Task<ApplicationUser?> FindByIdAsync(string id, CancellationToken ct = default)
    {
        return await _users.Find(x => x.Id == id).FirstOrDefaultAsync(ct);
    }

    public async Task<ApplicationUser> CreateAsync(string email, string password, IEnumerable<string> roles, CancellationToken ct = default)
    {
        var normalized = NormalizeEmail(email);
        var user = new ApplicationUser
        {
            Email = email.Trim(),
            EmailNormalized = normalized,
            Roles = roles.Distinct(StringComparer.OrdinalIgnoreCase).ToList()
        };

        user.PasswordHash = _hasher.HashPassword(user, password);

        await _users.InsertOneAsync(user, cancellationToken: ct);
        return user;
    }

    public Task<bool> CheckPasswordAsync(ApplicationUser user, string password, CancellationToken ct = default)
    {
        var result = _hasher.VerifyHashedPassword(user, user.PasswordHash, password);
        return Task.FromResult(result == PasswordVerificationResult.Success);
    }

    public Task<IReadOnlyList<string>> GetRolesAsync(ApplicationUser user, CancellationToken ct = default)
    {
        return Task.FromResult<IReadOnlyList<string>>(user.Roles);
    }

    public async Task AddRoleAsync(ApplicationUser user, string role, CancellationToken ct = default)
    {
        if (user.Roles.Any(r => string.Equals(r, role, StringComparison.OrdinalIgnoreCase)))
        {
            return;
        }

        var update = Builders<ApplicationUser>.Update.AddToSet(x => x.Roles, role);
        await _users.UpdateOneAsync(x => x.Id == user.Id, update, cancellationToken: ct);
        user.Roles.Add(role);
    }

    private static string NormalizeEmail(string email) => email.Trim().ToLowerInvariant();

    private void EnsureIndexes()
    {
        if (_indexesCreated)
        {
            return;
        }

        lock (IndexLock)
        {
            if (_indexesCreated)
            {
                return;
            }

            var keys = Builders<ApplicationUser>.IndexKeys.Ascending(x => x.EmailNormalized);
            var options = new CreateIndexOptions { Unique = true };
            var model = new CreateIndexModel<ApplicationUser>(keys, options);
            _users.Indexes.CreateOne(model);
            _indexesCreated = true;
        }
    }
}
