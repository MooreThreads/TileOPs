function bindOperatorFilters(entries, onChange) {
  const family = document.getElementById('family');
  const operator = document.getElementById('operator');
  const sorted = [...entries].sort((first, second) => first.name.localeCompare(second.name));

  function updateOperators() {
    const previous = operator.value;
    operator.replaceChildren(new Option('All operators', ''));
    for (const entry of sorted) {
      if (!family.value || entry.family === family.value) operator.add(new Option(entry.name, entry.name));
    }
    if ([...operator.options].some(option => option.value === previous)) operator.value = previous;
  }

  family.add(new Option('All families', ''));
  for (const name of [...new Set(entries.map(entry => entry.family))].sort()) family.add(new Option(name, name));
  family.addEventListener('change', () => { updateOperators(); onChange(); });
  operator.addEventListener('change', onChange);
  updateOperators();

  return {
    matches: (name, group) => (!family.value || group === family.value) && (!operator.value || name === operator.value),
    reset() {
      family.value = '';
      operator.value = '';
      updateOperators();
    },
  };
}
