# Contributing to MotionLens

Thank you for your interest in contributing to MotionLens! This document provides guidelines for contributing.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/MotionLens.git`
3. Install dependencies: `pip install -r requirements.txt`
4. Run tests: `python -m pytest tests/`

## Development Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dev dependencies
pip install -r requirements.txt
pip install pytest pytest-cov
```

## Code Style

- Follow PEP 8 conventions
- Use type hints where possible
- Add docstrings to all public functions and classes
- Keep functions focused and under 50 lines when possible

## Pull Request Process

1. Create a feature branch: `git checkout -b feature/your-feature-name`
2. Make your changes with tests
3. Ensure all tests pass: `python -m pytest tests/ -v`
4. Commit with conventional commit messages:
   - `feat: add new feature`
   - `fix: fix bug description`
   - `docs: update documentation`
   - `refactor: code refactoring`
   - `test: add/update tests`
5. Push and create a Pull Request

## Issue Reporting

When reporting issues, please include:
- Python version
- Operating system
- Steps to reproduce
- Expected vs actual behavior
- Error messages/stack traces

## Feature Requests

Feature requests are welcome! Please describe:
- The problem you're trying to solve
- Your proposed solution
- Any alternatives you've considered

Thank you for your contributions!
