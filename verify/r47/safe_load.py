import pickle, sys
SEEN = set()
class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        SEEN.add((module, name))
        if module.startswith('sympy.') and not name.startswith('_'):
            return super().find_class(module, name)
        raise pickle.UnpicklingError('blocked %s.%s' % (module, name))
def load(path):
    with open(path, 'rb') as fh:
        return Safe(fh).load()
if __name__ == '__main__':
    obj = load(sys.argv[1])
    for m, n in sorted(SEEN):
        print(m, n)
    print(type(obj), len(obj))
