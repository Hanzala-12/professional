# Contributing to Encrypted Traffic GNN

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

---

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork** locally:
   ```bash
   git clone https://github.com/Hanzala-12/encrypted-traffic-malware-classification-gnn.git
   cd encrypted-traffic-malware-classification-gnn
   ```
3. **Set up development environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # or venv\Scripts\activate on Windows
   pip install -r requirements.txt
   ```
4. **Create a feature branch:**
   ```bash
   git checkout -b feature/your-feature-name
   ```

---

## Development Guidelines

### Code Style

- Follow **PEP 8** style guide
- Use **type hints** for function signatures
- Maximum line length: **100 characters**
- Use **docstrings** for all public functions and classes

**Linting:**
```bash
ruff check src/ tests/
ruff format src/ tests/
```

**Type checking:**
```bash
mypy src/ --ignore-missing-imports
```

### Testing

- Add tests for all new features
- Ensure all existing tests pass
- Aim for >80% code coverage

**Run tests:**
```bash
pytest tests/ -v
pytest tests/ --cov=src --cov-report=html
```

### Commit Messages

Use clear, descriptive commit messages:

```
feat: add support for new dataset format
fix: correct edge construction in conversation graph
docs: update README with deployment instructions
test: add unit tests for SMOTE isolation
refactor: simplify preprocessing pipeline
```

**Format:**
- `feat:` — New feature
- `fix:` — Bug fix
- `docs:` — Documentation changes
- `test:` — Test additions or modifications
- `refactor:` — Code refactoring
- `perf:` — Performance improvements
- `chore:` — Maintenance tasks

---

## Pull Request Process

1. **Update documentation** if you've changed APIs or added features
2. **Add tests** for new functionality
3. **Ensure all tests pass:**
   ```bash
   pytest tests/ -v
   ruff check src/ tests/
   mypy src/ --ignore-missing-imports
   ```
4. **Update CHANGELOG.md** with your changes
5. **Submit pull request** with clear description of changes

**PR Description Template:**
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] All tests pass
- [ ] Added new tests for changes
- [ ] Manual testing completed

## Checklist
- [ ] Code follows style guidelines
- [ ] Documentation updated
- [ ] Tests added/updated
- [ ] CHANGELOG.md updated
```

---

## Areas for Contribution

### High Priority

- **Additional datasets:** Support for new network traffic datasets
- **Model architectures:** New GNN variants or baseline models
- **Evaluation metrics:** Additional security-relevant metrics
- **Performance optimization:** Speed improvements for large-scale datasets

### Medium Priority

- **Visualization:** Enhanced plotting and analysis tools
- **Documentation:** Tutorials, examples, and guides
- **Testing:** Increased test coverage
- **CI/CD:** Improved automation and deployment

### Low Priority

- **Code cleanup:** Refactoring and optimization
- **Bug fixes:** Address open issues
- **Minor features:** Small enhancements

---

## Reporting Issues

When reporting bugs or requesting features:

1. **Check existing issues** to avoid duplicates
2. **Use issue templates** when available
3. **Provide detailed information:**
   - Python version
   - Operating system
   - Steps to reproduce (for bugs)
   - Expected vs actual behavior
   - Error messages and stack traces

**Bug Report Template:**
```markdown
## Bug Description
Clear description of the bug

## Steps to Reproduce
1. Step 1
2. Step 2
3. ...

## Expected Behavior
What should happen

## Actual Behavior
What actually happens

## Environment
- Python version:
- OS:
- PyTorch version:
- PyTorch Geometric version:

## Additional Context
Any other relevant information
```

---

## Code Review Process

All submissions require review before merging:

1. **Automated checks** must pass (CI/CD)
2. **At least one maintainer** must approve
3. **All comments** must be addressed
4. **Conflicts** must be resolved

**Review criteria:**
- Code quality and style
- Test coverage
- Documentation completeness
- Performance impact
- Breaking changes

---

## Development Setup

### Optional Tools

**Pre-commit hooks:**
```bash
pip install pre-commit
pre-commit install
```

**Development dependencies:**
```bash
pip install pytest-cov black isort mypy ruff
```

### Running Experiments Locally

For testing changes to the training pipeline:

```bash
# Quick smoke test (1 model, 1 seed)
python src/train.py --model_type mlp --seed 42 --dataset unsw_nb15 --eval_mode inductive

# Full test (all models, 5 seeds) - takes several hours
python run_all.py --dataset unsw_nb15 --model all --seeds 42 43 44 45 46
```

---

## Questions?

- **GitHub Discussions:** For general questions and discussions
- **GitHub Issues:** For bug reports and feature requests
- **Email:** yaqoobhanzala@gmail.com for private inquiries

---

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for contributing! 
