#ifndef CLOCALE_H
#define CLOCALE_H
#include <locale>
#include <iostream>
#include <string>
namespace platform {
    struct separation : std::numpunct<char> {
        char do_decimal_point() const { return ','; }
        char do_thousands_sep() const { return '.'; }
        std::string do_grouping() const { return "\03"; }
    };
    // Locale with the separators of Platform's reports (1.234,56). It does not
    // depend on the locales installed in the system.
    inline std::locale numberLocale()
    {
        return std::locale(std::locale::classic(), new separation);
    }
    class ConfigLocale {
    public:
        explicit ConfigLocale()
        {
            std::locale mylocale(std::cout.getloc(), new separation);
            std::locale::global(mylocale);
            std::cout.imbue(mylocale);
        }
    };
}
#endif