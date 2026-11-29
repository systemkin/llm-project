# Сборка отчёта REPORT.pdf из LaTeX-источника.
# Требует LaTeX-дистрибутив (TeX Live или MiKTeX). Команды make — в WSL/Linux.
#
#   make            — собрать REPORT.pdf и положить в корень репозитория
#   make ENGINE=xelatex — собрать альтернативным движком (переменная в ВЕРХНЕМ регистре)
#   На MiKTeX (Windows) используйте .\compile-miktex.ps1 — в Makefile нет
#   флага -disable-installer (MiKTeX-специфичный), и на первом запуске он
#   может зависнуть на интерактивном приглашении установщика пакетов.
#   make clean      — удалить промежуточные файлы
ENGINE ?= pdflatex
REPORT := REPORT
ROOT_PDF := ../REPORT.pdf

# Движок с кириллицей по-разному: pdflatex использует fontenc/T2A, xelatex — fontspec.
# По умолчанию pdflatex (совместим с кириллической преамбулой в REPORT.tex).

.PHONY: all clean $(ROOT_PDF)

all: $(REPORT).pdf
	cp -f $(REPORT).pdf $(ROOT_PDF)
	@echo "Готово: $(ROOT_PDF)"

$(REPORT).pdf: $(REPORT).tex
	$(ENGINE) -interaction=nonstopmode -halt-on-error $(REPORT).tex
	$(ENGINE) -interaction=nonstopmode -halt-on-error $(REPORT).tex

$(ROOT_PDF): $(REPORT).pdf
	cp -f $(REPORT).pdf $(ROOT_PDF)

clean:
	rm -f $(REPORT).aux $(REPORT).log $(REPORT).out $(REPORT).toc $(REPORT).pdf $(ROOT_PDF)
